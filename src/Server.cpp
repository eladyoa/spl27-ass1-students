#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include "json.hpp"

#include "Server.h"
#include "Model.h"
#include "SchedulingPolicy.h"

using namespace std;
using json = nlohmann::json;

Config Server::readConfig(string configPath) const{
    std::ifstream input(configPath);
    json config;
    input >> config;
    // All the GPUs have the same block size.
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;
    for(auto& gpu: config["gpus"]){
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }
    vector<ModelConfig> modelConfigs;
    for(auto& model: config["models"]){
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }
    vector<RequestConfig> requestConfigs;
    for(auto& request: config["requests"]){
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if(typeStr != "generative" && typeStr != "text_embedder"){
            throw invalid_argument("invalid request type");
        }
        RequestType type = typeStr=="generative"?RequestType::Generative:RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0) {
            scriptedOutput = request["scripted_output"].get<string>();
        }
        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0) {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }
        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0) {
        throw invalid_argument("missing scheduling policy");
    }
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

const Model* Server::findModelById(const std::string& id) const {
    for (std::size_t i = 0; i < models.size(); ++i) {
        if (models[i]->getModelId() == id) {
            return models[i];
        }
    }
    return nullptr;
}

void Server::clear() {
    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i) {
        delete nonSubmittedRequests[i];
    }
    nonSubmittedRequests.clear();
    for (std::size_t i = 0; i < waitingRequests.size(); ++i) {
        delete waitingRequests[i];
    }
    waitingRequests.clear();
    for (std::size_t i = 0; i < activeRequests.size(); ++i) {
        delete activeRequests[i];
    }
    activeRequests.clear();
    activeRequestGpus.clear();
    for (std::size_t i = 0; i < models.size(); ++i) {
        delete models[i];
    }
    models.clear();
    gpus.clear();
    delete policy;
    policy = nullptr;
}

void Server::copyFrom(const Server& other) {
    gpus = other.gpus;
    cycle = other.cycle;
    activeRequestGpus = other.activeRequestGpus;

    for (std::size_t i = 0; i < other.models.size(); ++i) {
        models.push_back(new Model(*other.models[i]));
    }
    for (std::size_t i = 0; i < other.nonSubmittedRequests.size(); ++i) {
        const Model* m = findModelById(other.nonSubmittedRequests[i]->getModel().getModelId());
        nonSubmittedRequests.push_back(other.nonSubmittedRequests[i]->clone(*m));
    }
    for (std::size_t i = 0; i < other.waitingRequests.size(); ++i) {
        const Model* m = findModelById(other.waitingRequests[i]->getModel().getModelId());
        waitingRequests.push_back(other.waitingRequests[i]->clone(*m));
    }
    for (std::size_t i = 0; i < other.activeRequests.size(); ++i) {
        const Model* m = findModelById(other.activeRequests[i]->getModel().getModelId());
        activeRequests.push_back(other.activeRequests[i]->clone(*m));
    }
    policy = (other.policy != nullptr) ? other.policy->clone() : nullptr;
}

Server::Server(std::string configPath)
    : gpus(), models(), nonSubmittedRequests(), waitingRequests(),
      activeRequests(), activeRequestGpus(), policy(nullptr), cycle(0) {
    Config cfg = readConfig(configPath);
    for (std::size_t i = 0; i < cfg.gpus.size(); ++i) {
        std::size_t blocksNum = (cfg.blockSize > 0) ? (cfg.gpus[i].memoryBytes / cfg.blockSize) : 0;
        gpus.push_back(GPU(blocksNum, cfg.blockSize));
    }
    for (std::size_t i = 0; i < cfg.models.size(); ++i) {
        models.push_back(new Model(cfg.models[i].id, cfg.models[i].embeddingSize));
    }
    if (cfg.policy == "arrivalOrder") {
        policy = new ArrivalOrderPolicy();
    } else if (cfg.policy == "shortestJob") {
        policy = new ShortestJobPolicy();
    } else if (cfg.policy == "longestPrefix") {
        policy = new LongestPrefixPolicy();
    } else {
        clear();
        throw std::invalid_argument("invalid scheduling policy");
    }
    for (std::size_t i = 0; i < cfg.requests.size(); ++i) {
        const RequestConfig& rc = cfg.requests[i];
        const Model* m = findModelById(rc.modelId);
        if (m == nullptr) {
            clear();
            throw std::invalid_argument("unknown model id");
        }
        Request* req = nullptr;
        if (rc.type == RequestType::Generative) {
            req = new GenerativeRequest(static_cast<int>(rc.id), *m, rc.admissionCycle,
                                        rc.prompt, rc.scriptedOutput, rc.maxOutputTokens);
        } else {
            req = new EmbeddingRequest(static_cast<int>(rc.id), *m, rc.admissionCycle, rc.prompt);
        }
        nonSubmittedRequests.push_back(req);
    }
}

Server::~Server() {
    clear();
}

Server::Server(const Server& other)
    : gpus(), models(), nonSubmittedRequests(), waitingRequests(),
      activeRequests(), activeRequestGpus(), policy(nullptr), cycle(0) {
    copyFrom(other);
}

Server& Server::operator=(const Server& other) {
    if (this == &other) {
        return *this;
    }
    Server temp(other);
    std::swap(gpus, temp.gpus);
    std::swap(models, temp.models);
    std::swap(nonSubmittedRequests, temp.nonSubmittedRequests);
    std::swap(waitingRequests, temp.waitingRequests);
    std::swap(activeRequests, temp.activeRequests);
    std::swap(activeRequestGpus, temp.activeRequestGpus);
    std::swap(policy, temp.policy);
    std::swap(cycle, temp.cycle);
    return *this;
}

Server::Server(Server&& other) noexcept
    : gpus(std::move(other.gpus)),
      models(std::move(other.models)),
      nonSubmittedRequests(std::move(other.nonSubmittedRequests)),
      waitingRequests(std::move(other.waitingRequests)),
      activeRequests(std::move(other.activeRequests)),
      activeRequestGpus(std::move(other.activeRequestGpus)),
      policy(other.policy),
      cycle(other.cycle) {
    other.gpus.clear();
    other.models.clear();
    other.nonSubmittedRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.activeRequestGpus.clear();
    other.policy = nullptr;
    other.cycle = 0;
}

Server& Server::operator=(Server&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    clear();
    gpus = std::move(other.gpus);
    models = std::move(other.models);
    nonSubmittedRequests = std::move(other.nonSubmittedRequests);
    waitingRequests = std::move(other.waitingRequests);
    activeRequests = std::move(other.activeRequests);
    activeRequestGpus = std::move(other.activeRequestGpus);
    policy = other.policy;
    cycle = other.cycle;
    other.gpus.clear();
    other.models.clear();
    other.nonSubmittedRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.activeRequestGpus.clear();
    other.policy = nullptr;
    other.cycle = 0;
    return *this;
}

bool Server::step() {
    if (nonSubmittedRequests.empty() && waitingRequests.empty() && activeRequests.empty()) {
        return false;
    }

    std::vector<Request*> stillPending;
    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i) {
        Request* req = nonSubmittedRequests[i];
        if (req->getAdmissionCycle() == cycle) {
            bool fitsAny = false;
            std::size_t maxMem = req->getMaxNeededMemory();
            for (std::size_t g = 0; g < gpus.size(); ++g) {
                if (gpus[g].getBlocksForMemory(maxMem) <= gpus[g].getBlocksNum()) {
                    fitsAny = true;
                    break;
                }
            }
            if (!fitsAny) {
                std::cout << "rejected " << req->getId() << " cycle=" << cycle << std::endl;
                delete req;
            } else {
                waitingRequests.push_back(req);
            }
        } else {
            stillPending.push_back(req);
        }
    }
    nonSubmittedRequests = std::move(stillPending);

    if (!waitingRequests.empty() && policy != nullptr) {
        std::vector<const Request*> eligible(waitingRequests.begin(), waitingRequests.end());
        std::vector<int> order = policy->choose(eligible, gpus);
        std::vector<bool> admitted(waitingRequests.size(), false);

        for (std::size_t k = 0; k < order.size(); ++k) {
            std::size_t idx = static_cast<std::size_t>(order[k]);
            Request* req = waitingRequests[idx];
            std::vector<std::string> cacheable = req->getCacheableTokens();
            const std::string& modelId = req->getModel().getModelId();
            std::size_t embSize = req->getModel().getEmbeddingSize();

            std::size_t chosenGpu = gpus.size();
            std::size_t bestCachedBlocks = 0;
            std::size_t bestRequiredBlocks = 0;

            for (std::size_t g = 0; g < gpus.size(); ++g) {
                PrefixMatch match{0, {}};
                if (!cacheable.empty()) {
                    match = gpus[g].findLongestCachedPrefix(modelId, embSize, cacheable);
                }
                std::size_t idleCached = 0;
                for (std::size_t b = 0; b < match.blockIds.size(); ++b) {
                    if (gpus[g].isSlotIdle(match.blockIds[b])) {
                        ++idleCached;
                    }
                }
                std::size_t newBlocks = gpus[g].getBlocksForMemory(req->getNeededMemory(gpus[g]));
                std::size_t requiredSlots = newBlocks + idleCached;

                if (requiredSlots <= gpus[g].availableSlots()) {
                    std::size_t cachedBlocks = match.blockIds.size();
                    bool better = false;
                    if (chosenGpu == gpus.size()) {
                        better = true;
                    } else if (cachedBlocks != bestCachedBlocks) {
                        better = (cachedBlocks > bestCachedBlocks);
                    } else if (requiredSlots != bestRequiredBlocks) {
                        better = (requiredSlots < bestRequiredBlocks);
                    }
                    if (better) {
                        chosenGpu = g;
                        bestCachedBlocks = cachedBlocks;
                        bestRequiredBlocks = requiredSlots;
                    }
                }
            }

            if (chosenGpu < gpus.size()) {
                if (!cacheable.empty()) {
                    std::size_t bestSourceGpu = chosenGpu;
                    PrefixMatch chosenMatch = gpus[chosenGpu].findLongestCachedPrefix(modelId, embSize, cacheable);
                    std::size_t longestTokens = chosenMatch.matchedTokens;
                    std::vector<std::size_t> blocksToCopy;

                    for (std::size_t g = 0; g < gpus.size(); ++g) {
                        if (g == chosenGpu) {
                            continue;
                        }
                        PrefixMatch otherMatch = gpus[g].findLongestCachedPrefix(modelId, embSize, cacheable);
                        if (otherMatch.matchedTokens > longestTokens) {
                            longestTokens = otherMatch.matchedTokens;
                            bestSourceGpu = g;
                            blocksToCopy = otherMatch.blockIds;
                        }
                    }
                    if (bestSourceGpu != chosenGpu && !blocksToCopy.empty()) {
                        gpus[chosenGpu].copyMemoryFromOtherGPU(gpus[bestSourceGpu], blocksToCopy);
                    }
                }

                req->reserveMemory(gpus[chosenGpu]);
                admitted[idx] = true;
                activeRequests.push_back(req);
                activeRequestGpus.push_back(chosenGpu);
            }
        }

        std::vector<Request*> stillWaiting;
        for (std::size_t i = 0; i < waitingRequests.size(); ++i) {
            if (!admitted[i]) {
                stillWaiting.push_back(waitingRequests[i]);
            }
        }
        waitingRequests = std::move(stillWaiting);
    }

    std::vector<Request*> stillActive;
    std::vector<std::size_t> stillActiveGpus;
    for (std::size_t i = 0; i < activeRequests.size(); ++i) {
        Request* req = activeRequests[i];
        std::size_t gpuIdx = activeRequestGpus[i];
        req->act(gpus[gpuIdx]);
        if (req->finished()) {
            std::cout << "finished " << req->getId() << " cycle=" << cycle
                      << " gpu=" << gpuIdx << ": " << req->getOutput() << std::endl;
            req->deallocateMemory(gpus[gpuIdx]);
            delete req;
        } else {
            stillActive.push_back(req);
            stillActiveGpus.push_back(gpuIdx);
        }
    }
    activeRequests = std::move(stillActive);
    activeRequestGpus = std::move(stillActiveGpus);

    ++cycle;
    return true;
}

void Server::serve() {
    while (step()) {
    }
    std::size_t totalHits = 0;
    std::size_t totalEvictions = 0;
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        totalHits += gpus[i].getCacheHits();
        totalEvictions += gpus[i].getEvictions();
    }
    std::cout << "summary: cycles=" << cycle
              << " cache_hits=" << totalHits
              << " evictions=" << totalEvictions << std::endl;
}