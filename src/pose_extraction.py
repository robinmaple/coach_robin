import mediapipe as mp
import cv2

def extract_pose(frames):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    keypoints_seq = []

    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        if result.pose_landmarks:
            keypoints = []
            for lm in result.pose_landmarks.landmark:
                keypoints.append([lm.x, lm.y, lm.z])
            keypoints_seq.append(keypoints)
        else:
            keypoints_seq.append(None)

    pose.close()
    return keypoints_seq
