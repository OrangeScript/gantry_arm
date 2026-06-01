#pragma once

#include <vector>

#include <proj/weld_strategy_planner.hpp>

namespace proj
{

class WeldPoseSampler
{
public:
  explicit WeldPoseSampler(const WeldPlannerConfig& config);

  std::vector<WeldSample> buildSamples(const std::vector<geometry_msgs::msg::Point>& points) const;
  std::vector<PoseCandidate> generatePoseCandidates(const WeldSample& sample) const;

private:
  WeldPlannerConfig config_;
};

}  // namespace proj
