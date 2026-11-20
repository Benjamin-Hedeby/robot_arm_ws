#!/usr/bin/env python3
"""Serves an image topic to a web browser as an MJPEG stream: open http://<rover IP>:<port>/.

Made for watching the weed detector (yolo_detector's image_annotated) from a laptop or phone on the
rover's network. The rover PC usually has nobody logged in on its desktop, so an rqt window there
would have nowhere to show. web_video_server would do the same, but isn't installed; this needs only
the standard library and OpenCV.

Parameters: port (default 8080), jpeg_quality (default 70). Image topic: /image (remap it).
"""

import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

PAGE = b"""<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weed camera</title><style>body{margin:0;background:#111;color:#ccc;font:14px sans-serif}
img{display:block;width:100%;max-width:1280px;margin:auto}p{text-align:center}</style></head>
<body><img src="/stream"></body></html>"""


class ImageStream(Node):
    def __init__(self):
        super().__init__('image_stream')
        self.port = self.declare_parameter('port', 8080).value
        self.quality = self.declare_parameter('jpeg_quality', 70).value
        self.bridge = CvBridge()
        self.jpeg = None
        self.cond = threading.Condition()
        # Reliable, not best effort: a 1280x720 image is split into hundreds of UDP fragments, and with
        # best effort one lost fragment drops the whole image (measured: 0.4 of ~7 frames/s arrived).
        # Depth 1 keeps only the newest frame, so a slow browser never sees a backlog.
        self.create_subscription(Image, '/image', self.image_cb,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))

        node = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/stream':
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    last = None
                    try:
                        while rclpy.ok():
                            with node.cond:
                                node.cond.wait_for(lambda: node.jpeg is not last, timeout=1.0)
                                jpeg = node.jpeg
                            if jpeg is None or jpeg is last:
                                continue
                            last = jpeg
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                             + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                    except (BrokenPipeError, ConnectionResetError):
                        pass   # browser closed the page
                elif self.path in ('/', '/index.html'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html')
                    self.end_headers()
                    self.wfile.write(PAGE)
                else:
                    self.send_error(404)

            def log_message(self, *args):
                pass   # one line per request would flood the launch output

        self.server = ThreadingHTTPServer(('0.0.0.0', self.port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        ips = subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split()
        urls = ', '.join(f'http://{ip}:{self.port}/' for ip in ips if ':' not in ip) or f'port {self.port}'
        self.get_logger().info(f'Camera view: {urls} (topic {self.resolve_topic_name("/image")})')

    def image_cb(self, msg):
        ok, buf = cv2.imencode('.jpg', self.bridge.imgmsg_to_cv2(msg, 'bgr8'),
                               [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.cond.notify_all()


def main(args=None):
    rclpy.init(args=args)
    node = ImageStream()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
