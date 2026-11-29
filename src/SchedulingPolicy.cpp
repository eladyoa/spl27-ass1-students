#include "SchedulingPolicy.h"
#include "Request.h"
#include "GPU.h"
#include "Model.h"

#include <algorithm>
#include <numeric>

namespace {

std::size_t getMaxPrefixMatchAcrossGPUs(const Request* req, const std::vector<GPU>& gpus) {
    const std::vector<std::string> cacheable = req->getCacheableTokens();
    if (cacheable.empty()) {
        return 0;
    }

    const Model& m = req->getModel();
    std::size_t bestH = 0;
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        PrefixMatch match = gpus[i].findLongestCachedPrefix(
            m.getModelId(), m.getEmbeddingSize(), cacheable);
        if (match.matchedTokens > bestH) {
            bestH = match.matchedTokens;
        }
    }
    return bestH;
}

}

std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible,
                                            const std::vector<GPU>&) const {
    std::vector<int> order(eligible.size());
    std::iota(order.begin(), order.end(), 0);

    std::sort(order.begin(), order.end(), [&eligible](int idxA, int idxB) {
        const Request* a = eligible[idxA];
        const Request* b = eligible[idxB];
        if (a->getAdmissionCycle() != b->getAdmissionCycle()) {
            return a->getAdmissionCycle() < b->getAdmissionCycle();
        }
        return a->getId() < b->getId();
    });

    return order;
}

SchedulingPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy(*this);
}

std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible,
                                           const std::vector<GPU>& gpus) const {
    std::vector<int> order(eligible.size());
    std::iota(order.begin(), order.end(), 0);

    std::sort(order.begin(), order.end(), [&eligible, &gpus](int idxA, int idxB) {
        const Request* a = eligible[idxA];
        const Request* b = eligible[idxB];

        std::size_t blocksA = gpus.empty() ? 0 : gpus[0].getBlocksForMemory(a->getMaxNeededMemory());
        std::size_t blocksB = gpus.empty() ? 0 : gpus[0].getBlocksForMemory(b->getMaxNeededMemory());

        if (blocksA != blocksB) {
            return blocksA < blocksB;
        }
        return a->getId() < b->getId();
    });

    return order;
}

SchedulingPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy(*this);
}

std::vector<int> LongestPrefixPolicy::choose(const std::vector<const Request*>& eligible,
                                             const std::vector<GPU>& gpus) const {
    std::vector<int> order(eligible.size());
    std::iota(order.begin(), order.end(), 0);

    std::sort(order.begin(), order.end(), [&eligible, &gpus](int idxA, int idxB) {
        const Request* a = eligible[idxA];
        const Request* b = eligible[idxB];

        std::size_t hA = getMaxPrefixMatchAcrossGPUs(a, gpus);
        std::size_t hB = getMaxPrefixMatchAcrossGPUs(b, gpus);

        if (hA != hB) {
            return hA > hB;
        }
        return a->getId() < b->getId();
    });

    return order;
}

SchedulingPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy(*this);
}
