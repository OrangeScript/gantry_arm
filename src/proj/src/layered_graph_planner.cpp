#include <proj/layered_graph_planner.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace proj
{

LayeredGraphPlanner::LayeredGraphPlanner(const WeldPlannerConfig& config)
  : config_(config)
{
}

LayeredGraphResult LayeredGraphPlanner::solveLayeredGraph(const std::vector<std::vector<IKCandidate>>& layers,
                                                          const std::vector<WeldSample>& samples,
                                                          const StateValidityChecker& validity_checker) const
{
  LayeredGraphResult result;
  result.candidate_counts.reserve(layers.size());
  for (const auto& layer : layers) {
    result.candidate_counts.push_back(layer.size());
  }

  if (layers.empty() || samples.size() != layers.size()) {
    result.failure_reason = "Layered graph input is empty or inconsistent.";
    return result;
  }

  for (std::size_t index = 0; index < layers.size(); ++index) {
    if (layers[index].empty()) {
      std::ostringstream stream;
      stream << "No IK candidates at TCP sample layer " << index << ".";
      result.failure_reason = stream.str();
      return result;
    }
  }

  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<std::vector<double>> costs(layers.size());
  std::vector<std::vector<std::size_t>> parents(layers.size());

  for (std::size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
    costs[layer_index].assign(layers[layer_index].size(), infinity);
    parents[layer_index].assign(layers[layer_index].size(), std::numeric_limits<std::size_t>::max());
  }

  for (std::size_t candidate_index = 0; candidate_index < layers.front().size(); ++candidate_index) {
    costs.front()[candidate_index] = layers.front()[candidate_index].score;
  }

  for (std::size_t layer_index = 1; layer_index < layers.size(); ++layer_index) {
    const auto& previous_layer = layers[layer_index - 1];
    const auto& current_layer = layers[layer_index];
    for (std::size_t current_index = 0; current_index < current_layer.size(); ++current_index) {
      const auto& current = current_layer[current_index];
      for (std::size_t previous_index = 0; previous_index < previous_layer.size(); ++previous_index) {
        if (!std::isfinite(costs[layer_index - 1][previous_index])) {
          continue;
        }

        const auto& previous = previous_layer[previous_index];
        if (!validity_checker.validateEdge(
              previous, current, samples[layer_index].segment_start, samples[layer_index].segment_end)) {
          continue;
        }

        const double edge_cost =
          previous.state.distance(current.state, previous.state.getJointModelGroup(config_.planning_group)) *
          config_.joint_distance_weight;
        const double total_cost = costs[layer_index - 1][previous_index] + edge_cost + current.score;
        if (total_cost < costs[layer_index][current_index]) {
          costs[layer_index][current_index] = total_cost;
          parents[layer_index][current_index] = previous_index;
        }
      }
    }

    const bool layer_reachable = std::any_of(costs[layer_index].begin(), costs[layer_index].end(), [](double cost) {
      return std::isfinite(cost);
    });
    if (!layer_reachable) {
      std::ostringstream stream;
      stream << "All graph edges into TCP sample layer " << layer_index
             << " failed validation; collision or straight-line tolerance blocked the weld.";
      result.failure_reason = stream.str();
      return result;
    }
  }

  const auto& final_costs = costs.back();
  auto best_iterator = std::min_element(final_costs.begin(), final_costs.end());
  if (best_iterator == final_costs.end() || !std::isfinite(*best_iterator)) {
    result.failure_reason = "No reachable terminal candidate in layered graph.";
    return result;
  }

  std::vector<std::size_t> chain_indices(layers.size(), 0);
  chain_indices.back() = static_cast<std::size_t>(std::distance(final_costs.begin(), best_iterator));
  for (std::size_t reverse_layer = layers.size() - 1; reverse_layer > 0; --reverse_layer) {
    const std::size_t parent = parents[reverse_layer][chain_indices[reverse_layer]];
    if (parent == std::numeric_limits<std::size_t>::max()) {
      result.failure_reason = "Internal graph parent chain is incomplete.";
      return result;
    }
    chain_indices[reverse_layer - 1] = parent;
  }

  result.chain.reserve(layers.size());
  for (std::size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
    result.chain.push_back(layers[layer_index][chain_indices[layer_index]]);
  }
  result.success = true;
  return result;
}

}  // namespace proj
