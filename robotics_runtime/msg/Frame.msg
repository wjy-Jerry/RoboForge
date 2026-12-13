std_msgs/Header header
uint64 monotonic_ns
uint64 episode
uint32 tick
sensor_msgs/Image rgb
sensor_msgs/Image depth
# Pose of the MuJoCo camera in world coordinates (x right, y up, view along -z).
geometry_msgs/Pose camera
float64 focal_px
