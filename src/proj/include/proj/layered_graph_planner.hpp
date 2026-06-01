#pragma once

#include <vector>

#include <proj/ik_candidate_generator.hpp>
#include <proj/weld_strategy_planner.hpp>

namespace proj
{

class LayeredGraphPlanner
{
public:
  explicit LayeredGraphPlanner(const WeldPlannerConfig& config);

  LayeredGraphResult solveLayeredGraph(const std::vector<std::vector<IKCandidate>>& layers,
                                       const std::vector<WeldSample>& samples,
                                       const StateValidityChecker& validity_checker) const;

private:
  WeldPlannerConfig config_;
};

}  // namespace proj
