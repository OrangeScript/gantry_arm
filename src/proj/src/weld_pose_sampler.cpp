#include <proj/weld_pose_sampler.hpp>

#include <algorithm>
#include <cmath>

#include <Eigen/Geometry>

namespace proj
{
namespace
{
constexpr double kMinSegmentLength = 1e-6;

double distance(const geometry_msgs::msg::Point& lhs, const geometry_msgs::msg::Point& rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

Eigen::Vector3d toVector(const geometry_msgs::msg::Point& point)
{
  return Eigen::Vector3d(point.x, point.y, point.z);
}

Eigen::Vector3d normalizedOrFallback(const std::vector<double>& values, const Eigen::Vector3d& fallback)
{
  if (values.size() != 3) {
    return fallback.normalized();
  }

  Eigen::Vector3d vector(values[0], values[1], values[2]);
  if (vector.norm() < kMinSegmentLength) {
    return fallback.normalized();
  }
  return vector.normalized();
}

Eigen::Quaterniond toolOffsetQuaternion(const WeldPlannerConfig& config)
{
  if (config.tool_rpy_offset.size() != 3) {
    return Eigen::Quaterniond::Identity();
  }

  const Eigen::AngleAxisd roll(config.tool_rpy_offset[0], Eigen::Vector3d::UnitX());
  const Eigen::AngleAxisd pitch(config.tool_rpy_offset[1], Eigen::Vector3d::UnitY());
  const Eigen::AngleAxisd yaw(config.tool_rpy_offset[2], Eigen::Vector3d::UnitZ());
  return yaw * pitch * roll;
}

Eigen::Quaterniond baseOrientationForTangent(const Eigen::Vector3d& tangent,
                                             const Eigen::Vector3d& preferred_reference)
{
  const Eigen::Vector3d x_axis = tangent.normalized();
  Eigen::Vector3d reference = preferred_reference.normalized();
  if (std::abs(x_axis.dot(reference)) > 0.95) {
    reference = Eigen::Vector3d::UnitY();
  }
  if (std::abs(x_axis.dot(reference)) > 0.95) {
    reference = Eigen::Vector3d::UnitX();
  }

  const Eigen::Vector3d y_axis = reference.cross(x_axis).normalized();
  const Eigen::Vector3d z_axis = x_axis.cross(y_axis).normalized();

  Eigen::Matrix3d rotation;
  rotation.col(0) = x_axis;
  rotation.col(1) = y_axis;
  rotation.col(2) = z_axis;
  return Eigen::Quaterniond(rotation);
}

geometry_msgs::msg::Pose makePose(const geometry_msgs::msg::Point& seam_point,
                                  const Eigen::Quaterniond& orientation,
                                  double stickout)
{
  (void)stickout;
  Eigen::Quaterniond normalized = orientation.normalized();
  geometry_msgs::msg::Pose pose;
  pose.position = seam_point;
  pose.orientation.x = normalized.x();
  pose.orientation.y = normalized.y();
  pose.orientation.z = normalized.z();
  pose.orientation.w = normalized.w();
  return pose;
}
}  // namespace

WeldPoseSampler::WeldPoseSampler(const WeldPlannerConfig& config)
  : config_(config)
{
}

std::vector<WeldSample> WeldPoseSampler::buildSamples(const std::vector<geometry_msgs::msg::Point>& points) const
{
  std::vector<WeldSample> samples;
  if (points.size() < 2) {
    return samples;
  }

  const double step = std::max(0.001, config_.tcp_sample_step);
  for (std::size_t segment_index = 0; segment_index + 1 < points.size(); ++segment_index) {
    const auto& start = points[segment_index];
    const auto& end = points[segment_index + 1];
    const double length = distance(start, end);
    if (length < kMinSegmentLength) {
      continue;
    }

    const std::size_t intervals = static_cast<std::size_t>(std::max(1.0, std::ceil(length / step)));
    const std::size_t first_sample = samples.empty() ? 0 : 1;
    for (std::size_t index = first_sample; index <= intervals; ++index) {
      const double t = static_cast<double>(index) / static_cast<double>(intervals);
      WeldSample sample;
      sample.segment_start = start;
      sample.segment_end = end;
      sample.source_segment = segment_index;
      sample.point.x = start.x + (end.x - start.x) * t;
      sample.point.y = start.y + (end.y - start.y) * t;
      sample.point.z = start.z + (end.z - start.z) * t;
      samples.push_back(sample);
    }
  }

  return samples;
}

std::vector<PoseCandidate> WeldPoseSampler::generatePoseCandidates(const WeldSample& sample) const
{
  std::vector<PoseCandidate> candidates;

  const Eigen::Vector3d tangent = toVector(sample.segment_end) - toVector(sample.segment_start);
  if (tangent.norm() < kMinSegmentLength) {
    return candidates;
  }

  const Eigen::Vector3d reference =
    normalizedOrFallback(config_.orientation_reference_axis, Eigen::Vector3d::UnitZ());
  const Eigen::Quaterniond base_orientation = baseOrientationForTangent(tangent, reference);
  const Eigen::Quaterniond tool_offset = toolOffsetQuaternion(config_);

  const std::vector<double> roll_samples = config_.roll_samples.empty() ? std::vector<double>{ 0.0 } : config_.roll_samples;
  const std::vector<double> work_samples =
    config_.work_angle_samples.empty() ? std::vector<double>{ 0.0 } : config_.work_angle_samples;
  const std::vector<double> travel_samples =
    config_.travel_angle_samples.empty() ? std::vector<double>{ 0.0 } : config_.travel_angle_samples;
  const std::vector<double> stickout_samples =
    config_.stickout_samples.empty() ? std::vector<double>{ 0.0 } : config_.stickout_samples;

  candidates.reserve(roll_samples.size() * work_samples.size() * travel_samples.size() * stickout_samples.size());
  for (double roll : roll_samples) {
    for (double work_angle : work_samples) {
      for (double travel_angle : travel_samples) {
        for (double stickout : stickout_samples) {
          const Eigen::Quaterniond perturbation =
            Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()) *
            Eigen::AngleAxisd(work_angle, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(travel_angle, Eigen::Vector3d::UnitZ());
          PoseCandidate candidate;
          candidate.roll = roll;
          candidate.work_angle = work_angle;
          candidate.travel_angle = travel_angle;
          candidate.stickout = stickout;
          candidate.score = std::abs(roll) * 0.05 + std::abs(work_angle) + std::abs(travel_angle) +
                            std::abs(stickout) * 4.0;
          candidate.pose = makePose(sample.point, base_orientation * perturbation * tool_offset, stickout);
          candidates.push_back(candidate);
        }
      }
    }
  }

  std::sort(candidates.begin(), candidates.end(), [](const PoseCandidate& lhs, const PoseCandidate& rhs) {
    return lhs.score < rhs.score;
  });
  return candidates;
}

}  // namespace proj
