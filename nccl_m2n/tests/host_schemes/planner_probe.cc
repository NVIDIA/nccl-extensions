// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "nccl_host_plan.h"
#include <nlohmann/json.hpp>
#include <iostream>

using nlohmann::json;
int main() {
  try {
    json input;
    std::cin >> input;
    auto shape = input.at("shape").get<std::vector<size_t>>();
    auto sm = input.at("src").get<std::vector<int>>(), dm = input.at("dst").get<std::vector<int>>();
    ncclHost::Mesh src{sm.at(0), sm.at(1), sm.at(2)}, dst{dm.at(0), dm.at(1), dm.at(2)};
    auto scheme =
      input.at("scheme") == "striped" ? ncclHost::Scheme::StripedAllGather : ncclHost::Scheme::Rep0Broadcast;
    size_t element = input.value("element", 1);
    auto transfers = ncclHost::transfers(shape, src, dst, scheme);
    json result;
    result["transfers"] = json::array();
    for (const auto& t : transfers) {
      json reg = json::array();
      for (size_t i = 0; i < t.data.begin.size(); ++i) {
        reg.push_back({t.data.begin[i], t.data.end[i]});
      }
      result["transfers"].push_back({t.source, t.receiver, reg});
    }
    result["ranks"] = json::array();
    auto opJson = [&](const ncclHost::Operation& op) {
      const auto& v = op.view;
      auto box = ncclHost::copyBox(v, element);
      return json{{"peer", op.peer},
                  {"offset", v.offset},
                  {"extent", v.extent},
                  {"parent", v.parentShape},
                  {"contiguous", v.contiguous()},
                  {"linear", v.linearOffset()},
                  {"bytes", op.bytes},
                  {"scratch", op.scratchOffset},
                  {"box", {box.parentWidth, box.parentHeight, box.x, box.y, box.z, box.width, box.height, box.depth}}};
    };
    for (int rank = 0; rank < src.replicas * src.shards + dst.replicas * dst.shards; ++rank) {
      auto plan = ncclHost::plan(shape, src, dst, element, scheme, rank);
      json row{{"sends", json::array()},
               {"receives", json::array()},
               {"send_scratch", plan.sendScratch},
               {"recv_scratch", plan.receiveScratch},
               {"stripe_bytes", plan.stripeBytes},
               {"stripe_offset", plan.stripeOffset},
               {"destination_bytes", plan.destinationBytes}};
      for (const auto& op : plan.sends) {
        row["sends"].push_back(opJson(op));
      }
      for (const auto& op : plan.receives) {
        row["receives"].push_back(opJson(op));
      }
      result["ranks"].push_back(row);
    }
    std::cout << result.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
