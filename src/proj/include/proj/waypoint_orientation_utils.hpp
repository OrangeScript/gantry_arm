#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>

namespace proj::waypoint_orientation
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTinyValue = 1e-6;
constexpr double kDuplicatePointDistance = 1e-4;

inline geometry_msgs::msg::Quaternion toQuaternionMsg(const tf2::Quaternion& quaternion)
{
  geometry_msgs::msg::Quaternion message;
  message.x = quaternion.x();
  message.y = quaternion.y();
  message.z = quaternion.z();
  message.w = quaternion.w();
  return message;
}

inline double pointDistance(const geometry_msgs::msg::Point& lhs, const geometry_msgs::msg::Point& rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline tf2::Vector3 normalizedOrFallback(const std::vector<double>& values, const tf2::Vector3& fallback)
{
  if (values.size() != 3) {
    return fallback;
  }

  tf2::Vector3 vector(values[0], values[1], values[2]);
  if (vector.length2() < kTinyValue) {
    return fallback;
  }

  return vector.normalized();
}

inline std::vector<double> buildCenteredPitchSamples(int pitch_count, double pitch_range_rad)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(std::max(1, pitch_count)));

  if (pitch_count <= 1) {
    values.push_back(0.0);
    return values;
  }

  for (int pitch_index = 0; pitch_index < pitch_count; ++pitch_index) {
    const double pitch_ratio = static_cast<double>(pitch_index) / static_cast<double>(pitch_count - 1);
    values.push_back(-pitch_range_rad + 2.0 * pitch_range_rad * pitch_ratio);
  }

  std::stable_sort(values.begin(), values.end(), [](double lhs, double rhs) {
    const double lhs_abs = std::abs(lhs);
    const double rhs_abs = std::abs(rhs);
    if (std::abs(lhs_abs - rhs_abs) < kTinyValue) {
      return lhs > rhs;
    }
    return lhs_abs < rhs_abs;
  });

  return values;
}

inline std::vector<double> buildCenteredRollSamples(int roll_count)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(std::max(1, roll_count)));

  if (roll_count <= 1) {
    values.push_back(0.0);
    return values;
  }

  values.push_back(0.0);
  for (int step_index = 1; static_cast<int>(values.size()) < roll_count; ++step_index) {
    const double step = 2.0 * kPi * static_cast<double>(step_index) / static_cast<double>(roll_count);
    values.push_back(step);

    const bool is_half_turn = (roll_count % 2 == 0) && (step_index == roll_count / 2);
    if (!is_half_turn && static_cast<int>(values.size()) < roll_count) {
      values.push_back(-step);
    }
  }

  return values;
}

inline std::vector<geometry_msgs::msg::Point> collapsePhysicalPoints(const geometry_msgs::msg::PoseArray& message)
{
  std::vector<geometry_msgs::msg::Point> points;
  points.reserve(message.poses.size());

  for (const auto& pose : message.poses) {
    if (points.empty() || pointDistance(points.back(), pose.position) > kDuplicatePointDistance) {
      points.push_back(pose.position);
    }
  }

  return points;
}

inline std::pair<geometry_msgs::msg::Point, geometry_msgs::msg::Point>
referenceSegmentForPoint(std::size_t index, const std::vector<geometry_msgs::msg::Point>& points)
{
  if (index + 1 < points.size()) {
    return { points[index], points[index + 1] };
  }

  return { points[index - 1], points[index] };
}

inline tf2::Quaternion buildBaseOrientation(const geometry_msgs::msg::Point& from,
                                           const geometry_msgs::msg::Point& to,
                                           const std::vector<double>& orientation_reference_axis)
{
  tf2::Vector3 tangent(to.x - from.x, to.y - from.y, to.z - from.z);
  if (tangent.length2() < kTinyValue) {
    throw std::runtime_error("Cannot build a stable orientation from duplicate or near-duplicate points.");
  }
  tangent.normalize();

  tf2::Vector3 reference = normalizedOrFallback(orientation_reference_axis, tf2::Vector3(0.0, 0.0, -1.0));
  if (std::abs(tangent.dot(reference)) > 0.95) {
    reference = tf2::Vector3(0.0, 1.0, 0.0);
  }
  if (std::abs(tangent.dot(reference)) > 0.95) {
    reference = tf2::Vector3(1.0, 0.0, 0.0);
  }

  const tf2::Vector3 lateral = reference.cross(tangent).normalized();
  const tf2::Vector3 normal = tangent.cross(lateral).normalized();

  tf2::Matrix3x3 rotation(
    tangent.x(), lateral.x(), normal.x(),
    tangent.y(), lateral.y(), normal.y(),
    tangent.z(), lateral.z(), normal.z());

  tf2::Quaternion base_orientation;
  rotation.getRotation(base_orientation);
  base_orientation.normalize();
  return base_orientation;
}

inline std::vector<geometry_msgs::msg::Quaternion> sampleOrientationCandidates(
  std::size_t point_index,
  const std::vector<geometry_msgs::msg::Point>& points,
  const std::vector<double>& orientation_reference_axis,
  const tf2::Quaternion& tool_offset,
  int num_roll_samples,
  int num_pitch_samples,
  double pitch_range_degrees)
{
  const auto [from, to] = referenceSegmentForPoint(point_index, points);
  const tf2::Quaternion base_orientation = buildBaseOrientation(from, to, orientation_reference_axis);

  const int roll_count = std::max(1, num_roll_samples);
  const int pitch_count = std::max(1, num_pitch_samples);
  const double pitch_range_rad = pitch_range_degrees * kPi / 180.0;
  const auto pitch_samples = buildCenteredPitchSamples(pitch_count, pitch_range_rad);
  const auto roll_samples = buildCenteredRollSamples(roll_count);

  std::vector<geometry_msgs::msg::Quaternion> candidates;
  candidates.reserve(static_cast<std::size_t>(roll_count * pitch_count));

  for (double pitch : pitch_samples) {
    tf2::Quaternion local_pitch;
    local_pitch.setRPY(0.0, pitch, 0.0);
    local_pitch.normalize();

    for (double roll : roll_samples) {
      tf2::Quaternion local_roll;
      local_roll.setRPY(roll, 0.0, 0.0);
      local_roll.normalize();

      tf2::Quaternion candidate = base_orientation * local_pitch * local_roll * tool_offset;
      candidate.normalize();
      candidates.push_back(toQuaternionMsg(candidate));
    }
  }

  return candidates;
}
}  // namespace proj::waypoint_orientation