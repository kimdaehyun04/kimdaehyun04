#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist

class LimoDriver:
    def __init__(self):
        rospy.init_node('limo_main_driver', anonymous=True)
        
        self.image_sub = rospy.Subscriber("/usb_cam/image_raw", Image, self.image_callback)
        self.scan_sub = rospy.Subscriber("/scan", LaserScan, self.scan_callback)
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        
        self.bridge = CvBridge()
        self.twist = Twist()

        self.mode = "LINE"
        self.is_backing_up = False
        self.last_steering_dir = -1 
        
        # [v14.15] 진입 성공 플래그 & 빨간색 카운트
        self.cone_entry_success = False
        self.current_red_cnt = 0
        
        self.last_wiggle_time = rospy.Time.now()
        
        # 파라미터
        self.cooldown_duration = 0.2   
        self.avoid_trigger_dist = 0.6  
        self.stop_dist = 0.12           
        
        self.lower_red1 = np.array([0, 100, 100])
        self.upper_red1 = np.array([10, 255, 255])
        self.lower_red2 = np.array([160, 100, 100])
        self.upper_red2 = np.array([180, 255, 255])
        self.lower_white = np.array([0, 0, 150])
        self.upper_white = np.array([180, 50, 255])

        # 노란색 인식 범위 및 모드 플래그
        self.lower_yellow = np.array([20, 100, 100]) 
        self.upper_yellow = np.array([40, 255, 255])
        
        self.avoid_yellow_mode = False 
        
        self.base_speed = 0.3
        self.turn_sensitivity = 60.0
        self.rate = rospy.Rate(10)

        self.left_score = 0
        self.right_score = 0
        self.current_min_dist = 10.0

    def scan_callback(self, msg):
        if self.is_backing_up: return

        if (rospy.Time.now() - self.last_wiggle_time).to_sec() < self.cooldown_duration:
            self.mode = "LINE" 
            return

        ranges = np.array(msg.ranges)
        ranges = np.nan_to_num(ranges, nan=10.0, posinf=10.0, neginf=10.0)
        ranges[ranges == 0] = 10.0
        
        size = len(ranges)
        front_ranges = ranges[int(size*0.35) : int(size*0.65)]
        
        if len(front_ranges) == 0: return
        min_dist = np.min(front_ranges)
        self.current_min_dist = min_dist 

        mid_idx = int(len(front_ranges) / 2)
        right_part = front_ranges[:mid_idx]
        left_part = front_ranges[mid_idx:]
        right_avg = np.mean(right_part) if len(right_part) > 0 else 0
        left_avg = np.mean(left_part) if len(left_part) > 0 else 0

        if left_avg > right_avg:
            self.left_score = min(self.left_score + 2, 50)
            self.right_score = max(self.right_score - 1, 0)
        else:
            self.right_score = min(self.right_score + 2, 50)
            self.left_score = max(self.left_score - 1, 0)

        if min_dist < self.stop_dist:
            if self.current_red_cnt > 2000: return 
            
            rospy.logwarn(f" [충돌 임박] {min_dist:.2f}m! 탈출!")
            best_dir = 1 if self.left_score > self.right_score else -1
            self.execute_wiggle_accumulated(best_dir)
            self.left_score = 0; self.right_score = 0
            return

        if min_dist < self.avoid_trigger_dist:
            self.mode = "OBSTACLE_NEAR"
        else:
            self.mode = "LINE"

    def image_callback(self, msg):
        if self.is_backing_up: return
        if (rospy.Time.now() - self.last_wiggle_time).to_sec() < self.cooldown_duration: return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e: return

        h, w, d = cv_image.shape
        
        # 1. 빨간색 카운트
        crop_bottom = cv_image[int(h*0.6):h, 0:w]
        hsv_bottom = cv2.cvtColor(crop_bottom, cv2.COLOR_BGR2HSV)
        mask_r1 = cv2.inRange(hsv_bottom, self.lower_red1, self.upper_red1)
        mask_r2 = cv2.inRange(hsv_bottom, self.lower_red2, self.upper_red2)
        mask_red = cv2.add(mask_r1, mask_r2)
        
        self.current_red_cnt = cv2.countNonZero(mask_red)

        # 2. 라바콘 구간 로직
        if self.mode == "OBSTACLE_NEAR" and self.current_min_dist < 0.6:
            if self.current_red_cnt > 3000:
                if self.cone_entry_success:
                    self.drive_through_cones(cv_image, w, h)
                    return

                half_w = int(w/2)
                left_red_cnt = cv2.countNonZero(mask_red[:, :half_w])
                right_red_cnt = cv2.countNonZero(mask_red[:, half_w:])
                min_detect = 500

                if left_red_cnt > min_detect and right_red_cnt > min_detect:
                    rospy.loginfo(f" 양쪽 감지 -> 정렬 생략!")
                    self.cone_entry_success = True 
                    self.drive_through_cones(cv_image, w, h)
                    return

                if right_red_cnt > min_detect and left_red_cnt <= min_detect:
                    rospy.logwarn(f" 우측 쏠림 -> 정렬")
                    self.execute_cone_align_straight(steer_dir=1)
                    return

                elif left_red_cnt > min_detect and right_red_cnt <= min_detect:
                    rospy.logwarn(f" 좌측 쏠림 -> 정렬")
                    self.execute_cone_align_straight(steer_dir=-1)
                    return

        # [모드 변경] 빨간색 소멸 감지
        if self.cone_entry_success and not self.avoid_yellow_mode:
            if self.current_red_cnt < 100:
                rospy.logwarn("!!! 빨간색 소멸 확인 -> [White + Yellow] 회피 모드 활성화 !!!")
                self.avoid_yellow_mode = True

        # ----------------------------------------------------------------
        # 평소 주행 (라인 트레이싱)
        # ----------------------------------------------------------------
        crop_std = cv_image[int(h/2):h, 0:w]
        hsv_std = cv2.cvtColor(crop_std, cv2.COLOR_BGR2HSV)
        
        mask_white = cv2.inRange(hsv_std, self.lower_white, self.upper_white)
        mask_yellow = cv2.inRange(hsv_std, self.lower_yellow, self.upper_yellow)

        # 마스크 선택
        if self.avoid_yellow_mode:
            mask_obstacles = cv2.add(mask_white, mask_yellow)
        else:
            mask_obstacles = mask_white

        # ===============================================================
        # [추가됨] 장애물 부풀리기 (Dilation) - 선 밟기 방지
        # ===============================================================
        # kernel_size가 클수록 선이 더 두꺼워져서 로봇이 안쪽으로 더 들어갑니다.
        # (5, 5) 정도면 적당하지만, 여전히 밟는다면 (7, 7)이나 (9, 9)로 늘려보세요.
        kernel_size = 5
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        # 하얀색/노란색 선을 팽창시켜서 벽을 두껍게 만듦
        mask_obstacles = cv2.dilate(mask_obstacles, kernel, iterations=1)
        # ===============================================================

        mask_road = cv2.bitwise_not(mask_obstacles)
        
        self.drive_by_mask(mask_road, w, is_cone_mode=False)

    def drive_through_cones(self, cv_image, w, h):
        crop_full = cv_image[int(h/2):h, 0:w]
        hsv_full = cv2.cvtColor(crop_full, cv2.COLOR_BGR2HSV)
        mask_r1_f = cv2.inRange(hsv_full, self.lower_red1, self.upper_red1)
        mask_r2_f = cv2.inRange(hsv_full, self.lower_red2, self.upper_red2)
        mask_red_full = cv2.add(mask_r1_f, mask_r2_f)
        
        mask_safe = cv2.bitwise_not(mask_red_full)
        self.drive_by_mask(mask_safe, w, is_cone_mode=True)

    def drive_by_mask(self, mask, w, is_cone_mode):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_cnt = None
        max_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > max_area:
                max_area = area
                best_cnt = cnt
        
        if best_cnt is not None and max_area > 100:
            M = cv2.moments(best_cnt)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                err = cx - w/2
                
                sens = 60.0 if is_cone_mode else 80.0
                angular_z = -float(err) / sens
                
                self.twist.linear.x = self.base_speed
                self.twist.angular.z = angular_z
                
                if abs(angular_z) > 0.1:
                    self.last_steering_dir = 1 if angular_z > 0 else -1
            else:
                self.twist.linear.x = 0.0; self.twist.angular.z = 0.0
        else:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0

        self.cmd_vel_pub.publish(self.twist)

    def execute_cone_align_straight(self, steer_dir):
        self.is_backing_up = True
        self.twist.linear.x = 0.0; self.twist.angular.z = 0.0
        self.cmd_vel_pub.publish(self.twist); self.rate.sleep()
        
        rospy.loginfo(f" 정렬 후진")
        end_time = rospy.Time.now() + rospy.Duration(1.5)
        while rospy.Time.now() < end_time:
            self.twist.linear.x = -0.2 
            self.twist.angular.z = steer_dir * 1.0 
            self.cmd_vel_pub.publish(self.twist); self.rate.sleep()

        self.twist.linear.x = 0.0; self.twist.angular.z = 0.0
        self.cmd_vel_pub.publish(self.twist); self.rate.sleep()
        
        rospy.loginfo(" 정렬 전진!")
        end_time = rospy.Time.now() + rospy.Duration(1.5) 
        while rospy.Time.now() < end_time:
            self.twist.linear.x = 0.2
            self.twist.angular.z = 0.0 
            self.cmd_vel_pub.publish(self.twist); self.rate.sleep()

        self.is_backing_up = False
        self.last_wiggle_time = rospy.Time.now()
        self.cone_entry_success = True

    def execute_wiggle_accumulated(self, best_dir):
        self.is_backing_up = True
        self.twist.linear.x = 0.0; self.twist.angular.z = 0.0
        self.cmd_vel_pub.publish(self.twist); self.rate.sleep()
        
        rospy.loginfo(" 탈출 후진")
        end_time = rospy.Time.now() + rospy.Duration(2.0)
        while rospy.Time.now() < end_time:
            self.twist.linear.x = -0.25; self.twist.angular.z = 0.0  
            self.cmd_vel_pub.publish(self.twist); self.rate.sleep()

        self.twist.linear.x = 0.0; self.twist.angular.z = 0.0
        self.cmd_vel_pub.publish(self.twist); self.rate.sleep()
        
        self.is_backing_up = False
        self.last_wiggle_time = rospy.Time.now()

if __name__ == '__main__':
    try:
        driver = LimoDriver()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
