#!/usr/bin/env python3
"""Weed detector (YOLO11n, 47 OPPD classes) running on the host PC instead of on the OAK-D.

The OAK's RVC2 chip can't run YOLO11 at the 832 px training size ('CMX memory is not enough'), and at
640 it manages only ~1.5 detections/s. On the Mini PC's CPU, OpenVINO runs the 832 model at ~40 FPS
(~18 per camera with two cameras), so the camera now only supplies RGB + aligned depth.

Output matches what depthai_ros_driver published with i_nn_type 'spatial' -- Detection3DArray on
/oak/nn/spatial_detections, class_id = label index as a string, position in metres in the RGB optical
frame -- so detections_republish, spatial_overlay and spatial_visualizer work unchanged. Depth uses the
same settings the driver had in camera_yolo8s.yaml: median over the centre 50% of the box, 0.1-10 m.
The z published here is the stereo depth; detections_republish replaces it with the arm's ToF reading.

Weed / not weed only (single_class, default on): the model's 47 OPPD species are all weeds, so every
box becomes class_id 'weed', and anything without a box is not a weed. Telling the species apart is
the error-prone part (mAP50 0.64 over 47 classes), and detections_republish locks onto one class_id
and drops samples whose class flips between frames -- with one class that can't happen. NMS is
class-agnostic, so one plant scored as two species gives one box, not two.

Needs ultralytics + openvino, which live in kridtbot_ws/.venv, not in the system python, so
arm_bringup.launch.py starts this with that interpreter (the 'yolo_python' launch arg). By hand:
  ~/kridtbot_ws/.venv/bin/python install/spatial_detector/lib/spatial_detector/yolo_detector
"""

import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose


class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        self.model_path = self.declare_parameter('model_path', '').value
        self.imgsz = self.declare_parameter('imgsz', 832).value
        # Same thresholds as the on-camera network had (yolo8s.json). detections_republish applies its
        # own 0.5 score cut before using a detection, so low-score boxes only reach the visualizers.
        self.conf = self.declare_parameter('confidence_threshold', 0.2).value
        self.iou = self.declare_parameter('iou_threshold', 0.2).value
        # Cap on inference rate. The arm only measures while stopped, so ~10/s is plenty, and it leaves
        # CPU for the second (look-ahead) camera, which shares the cores: two unthrottled streams drop
        # the total from ~46 to ~31 inferences/s. Measured on the arm camera: the full 10/s, also with
        # image_stream running (a run takes ~35 ms). It was ~7.5/s with best-effort subscriptions.
        self.max_rate = self.declare_parameter('max_rate', 10.0).value
        self.bb_scale = self.declare_parameter('bb_scale_factor', 0.5).value
        self.depth_min_mm = self.declare_parameter('depth_threshold_lower', 100).value
        self.depth_max_mm = self.declare_parameter('depth_threshold_upper', 10000).value
        self.single_class = self.declare_parameter('single_class', True).value
        # Only for the colours in the annotated image: boxes at or above this are ones
        # detections_republish would actually use (its score_limit), the rest are drawn dimmer.
        self.pick_score = self.declare_parameter('pick_score', 0.5).value

        try:
            from ultralytics import YOLO
        except ImportError:
            raise RuntimeError('ultralytics not found: run this node with ~/kridtbot_ws/.venv/bin/python '
                               '(arm_bringup.launch.py does, via its yolo_python argument)')
        if not self.model_path:
            raise RuntimeError("parameter 'model_path' (OpenVINO model folder) is not set")
        self.model = YOLO(self.model_path, task='detect')
        # The first call compiles the network (~1 s); do it now, not on the first camera frame.
        self.model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=self.imgsz, verbose=False)

        self.bridge = CvBridge()
        self.K = None
        self.next_run = 0.0
        self.pub = self.create_publisher(Detection3DArray, '/oak/nn/spatial_detections', 10)
        # Camera image with the boxes drawn in, for watching the detector (image_stream serves it to a
        # browser). Only drawn while something subscribes, so it costs nothing otherwise.
        self.annotated_pub = self.create_publisher(Image, '/oak/nn/image_annotated', 1)
        self.create_subscription(CameraInfo, '/oak/rgb/camera_info', self.info_cb, 10)
        # Reliable, not best effort: these images are split into hundreds of UDP fragments, and with best
        # effort one lost fragment drops the whole image. Depth 2 keeps only the newest frames, so when
        # inference falls behind, old frames are dropped instead of queued.
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        rgb_sub = Subscriber(self, Image, '/oak/rgb/image_rect', qos_profile=qos)
        depth_sub = Subscriber(self, Image, '/oak/stereo/image_raw', qos_profile=qos)
        self.sync = ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=5, slop=0.05)
        self.sync.registerCallback(self.frame_cb)
        self.get_logger().info(f'YOLO detector ready: {self.model_path} @ {self.imgsz} px, '
                               f'max {self.max_rate:.0f}/s, '
                               f'{"weed / not weed" if self.single_class else "47 species"}. '
                               'Waiting for camera frames...')

    def info_cb(self, msg):
        self.K = msg.k

    def frame_cb(self, rgb_msg, depth_msg):
        now = time.monotonic()
        if self.K is None or now < self.next_run:
            return
        # Step a fixed schedule rather than 'period since the last run': with 20 FPS input and 10/s cap,
        # jitter would otherwise often skip to the third frame and give ~7.5/s. If inference falls
        # behind, restart the schedule from now instead of bursting to catch up.
        period = 1.0 / self.max_rate
        self.next_run = self.next_run + period if now - self.next_run < period else now + period

        frame = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough')   # uint16, mm, aligned to RGB
        # Aligned depth normally has the RGB size, but scale anyway in case the driver config changes.
        sx = depth.shape[1] / frame.shape[1]
        sy = depth.shape[0] / frame.shape[0]
        fx, cx, fy, cy = self.K[0], self.K[2], self.K[4], self.K[5]

        result = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                    agnostic_nms=self.single_class, verbose=False)[0]

        out = Detection3DArray()
        out.header = rgb_msg.header
        no_depth = 0
        drawn = []   # (box, label, score, z or None)
        for (x1, y1, x2, y2), cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                                result.boxes.conf.tolist()):
            u, v = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) * self.bb_scale / 2, (y2 - y1) * self.bb_scale / 2
            roi = depth[int((v - hh) * sy):int((v + hh) * sy) + 1, int((u - hw) * sx):int((u + hw) * sx) + 1]
            valid = roi[(roi >= self.depth_min_mm) & (roi <= self.depth_max_mm)]
            if valid.size == 0:
                # The driver published these with XYZ = 0, which detections_republish would take as a
                # weed straight under the camera. Drop them instead.
                no_depth += 1
                drawn.append(((x1, y1, x2, y2), cls, score, None))
                continue
            z = float(np.median(valid)) / 1000.0
            drawn.append(((x1, y1, x2, y2), cls, score, z))

            det = Detection3D()
            det.header = rgb_msg.header
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = 'weed' if self.single_class else str(int(cls))
            hyp.hypothesis.score = float(score)
            # Optical frame (x right, y down, z forward), same as orange_detections and as the overlay
            # nodes assume when they project back with u = fx*x/z + cx.
            hyp.pose.pose.position.x = (u - cx) * z / fx
            hyp.pose.pose.position.y = (v - cy) * z / fy
            hyp.pose.pose.position.z = z
            hyp.pose.pose.orientation.w = 1.0
            det.results.append(hyp)
            det.bbox.center.position = hyp.pose.pose.position
            det.bbox.center.orientation.w = 1.0
            # Box size in metres at the measured depth; spatial_visualizer projects it back to pixels.
            det.bbox.size.x = (x2 - x1) * z / fx
            det.bbox.size.y = (y2 - y1) * z / fy
            out.detections.append(det)

        if no_depth:
            self.get_logger().warn(f'{no_depth} detection(s) without valid depth dropped',
                                   throttle_duration_sec=2.0)
        self.pub.publish(out)
        if self.annotated_pub.get_subscription_count() > 0:
            self.publish_annotated(frame, rgb_msg.header, drawn, result.names)

    def publish_annotated(self, frame, header, drawn, names):
        # Green: would be picked (score >= pick_score). Yellow: seen, but below the pick score.
        # Grey: no valid depth, dropped. Drawing on the frame in place is fine: it isn't used after this.
        for (x1, y1, x2, y2), cls, score, z in drawn:
            name = 'weed' if self.single_class else names[int(cls)]
            if z is None:
                colour, text = (160, 160, 160), f'{name} {score:.2f} no depth'
            else:
                colour = (0, 220, 0) if score >= self.pick_score else (0, 220, 255)
                text = f'{name} {score:.2f} {z:.2f} m'
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, colour, 3)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(p1[1], th + 8)
            cv2.rectangle(frame, (p1[0], ty - th - 8), (p1[0] + tw + 6, ty), colour, -1)
            cv2.putText(frame, text, (p1[0] + 3, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        status = f'{len(drawn)} detected' if drawn else 'no weed'
        org = (12, frame.shape[0] - 16)   # bottom left, clear of the box labels
        cv2.putText(frame, status, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(frame, status, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        msg.header = header
        self.annotated_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
