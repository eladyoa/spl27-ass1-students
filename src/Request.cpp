#include <algorithm>
#include <sstream>
#include "Request.h"
#include "Model.h"
#include "GPU.h"

Request::Request(int id, const Model& model, int admissionCycle, std::string prompt)
    : id(id), model(model), admissionCycle(admissionCycle), tokens(model.tokenizer(prompt)),
      memoryBlocks(), reservedBlocks(0){
}

void Request::deallocateMemory(GPU& gpu){
    std::size_t unused = getNeedToUnreserve();
    if(unused > 0){
        gpu.unreserve(unused, *this);
        if(reservedBlocks >= unused){
            reservedBlocks -= unused;
        }else{
            reservedBlocks = 0;
        }
    }
    for(std::size_t i = 0; i < memoryBlocks.size(); ++i){
        gpu.release(memoryBlocks[i]);
    }
    memoryBlocks.clear();
    reservedBlocks = 0;
}

int Request::getId() const{
    return id;
}

const Model& Request::getModel() const{
    return model;
}

int Request::getAdmissionCycle() const{
    return admissionCycle;
}

GenerativeRequest::GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt,
                                   std::string scriptedOutput, std::size_t maxOutputTokens)
    : Request(id, model, admissionCycle, prompt), scriptedOutput(scriptedOutput), maxOutputTokens(maxOutputTokens),
      outputTokens(), processedPromptTokens(0), producedOutputTokens(0), usedBlocksCount(0){
    std::vector<std::string> parsed = tokenizeScriptedOutput();
    std::size_t limit = std::min(maxOutputTokens, parsed.size());
    outputTokens.assign(parsed.begin(), parsed.begin() + static_cast<long>(limit));
}

std::vector<std::string> GenerativeRequest::tokenizeScriptedOutput() const{
    std::vector<std::string> result;
    std::istringstream iss(scriptedOutput);
    std::string word;
    while(iss >> word){
        std::vector<std::string> clean = model.tokenizer(word);
        for(std::size_t i = 0; i < clean.size(); ++i){
            result.push_back(clean[i]);
        }
    }
    return result;
}

std::vector<std::string> GenerativeRequest::currentSequenceUpToToken(std::size_t tokenIndex) const{
    std::vector<std::string> seq;
    for(std::size_t i = 0; i < tokens.size() && seq.size() <= tokenIndex; ++i){
        seq.push_back(tokens[i]);
    }
    for(std::size_t j = 0; j < producedOutputTokens && seq.size() <= tokenIndex; ++j){
        seq.push_back(outputTokens[j]);
    }
    return seq;
}

std::size_t GenerativeRequest::getNeededMemory(const GPU& gpu) const{
    std::size_t n = tokens.size();
    std::size_t m = maxOutputTokens;
    std::size_t h = 0;
    if(!tokens.empty()){
        PrefixMatch match = gpu.findLongestCachedPrefix(model.getModelId(), model.getEmbeddingSize(), tokens);
        h = match.matchedTokens;
    }
    std::size_t remainingPrompt = (processedPromptTokens > h) ? (n - processedPromptTokens) : (n - h);
    std::size_t remainingOutput = (m > producedOutputTokens) ? (m - producedOutputTokens) : 0;
    return model.getEmbeddingSize() * (remainingPrompt + remainingOutput);
}

std::size_t GenerativeRequest::getMaxNeededMemory() const{
    return model.getEmbeddingSize() * (tokens.size() + maxOutputTokens);
}

std::vector<std::string> GenerativeRequest::getCacheableTokens() const{
    return tokens;
}

void GenerativeRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const{
    gpu.addMemoryBlock(*this, slot);
}

Request* GenerativeRequest::clone(const Model& targetModel) const{
    GenerativeRequest* copy = new GenerativeRequest(id, targetModel, admissionCycle, "", scriptedOutput, maxOutputTokens);
    copy->tokens = tokens;
    copy->memoryBlocks = memoryBlocks;
    copy->reservedBlocks = reservedBlocks;
    copy->outputTokens = outputTokens;
    copy->processedPromptTokens = processedPromptTokens;
    copy->producedOutputTokens = producedOutputTokens;
    copy->usedBlocksCount = usedBlocksCount;
    return copy;
}

void GenerativeRequest::reserveMemory(GPU& gpu){
    PrefixMatch match{0, {}};
    if(!tokens.empty()){
        match = gpu.findLongestCachedPrefix(model.getModelId(), model.getEmbeddingSize(), tokens);
    }
    for(std::size_t i = 0; i < match.blockIds.size(); ++i){
        gpu.acquire(match.blockIds[i]);
        memoryBlocks.push_back(match.blockIds[i]);
    }
    if(match.matchedTokens > processedPromptTokens){
        processedPromptTokens = match.matchedTokens;
    }
    std::size_t neededBlocks = gpu.getBlocksForMemory(getNeededMemory(gpu));
    if(neededBlocks > 0){
        gpu.reserve(neededBlocks, *this);
        reservedBlocks += neededBlocks;
    }
}

std::size_t GenerativeRequest::getNeedToUnreserve() const{
    return (reservedBlocks > usedBlocksCount) ? (reservedBlocks - usedBlocksCount) : 0;
}

bool GenerativeRequest::finished() const{
    bool donePrompt = (processedPromptTokens >= tokens.size());
    bool doneOutput = (producedOutputTokens >= outputTokens.size()) || (producedOutputTokens >= maxOutputTokens);
    return donePrompt && doneOutput;
}

void GenerativeRequest::act(GPU& gpu){
    if(finished()){
        return;
    }
    std::size_t embSize = model.getEmbeddingSize();
    std::size_t blkSize = gpu.getBlockSize();
    std::size_t tokensPerBlock = (embSize > 0) ? (blkSize / embSize) : 1;
    if(tokensPerBlock == 0){
        tokensPerBlock = 1;
    }
    bool isPromptStep = (processedPromptTokens < tokens.size());
    std::size_t globalTokenIdx = isPromptStep ? processedPromptTokens : (tokens.size() + producedOutputTokens);
    std::size_t blockOrdinal = globalTokenIdx / tokensPerBlock;
    std::size_t offsetInBlock = (globalTokenIdx % tokensPerBlock) * embSize;
    while(memoryBlocks.size() <= blockOrdinal){
        std::size_t slot = gpu.allocateBlock(*this);
        memoryBlocks.push_back(slot);
        ++usedBlocksCount;
    }
    std::vector<std::string> prefixSeq = currentSequenceUpToToken(globalTokenIdx);
    model.generateTokenEmbedding(prefixSeq, gpu, memoryBlocks[blockOrdinal], offsetInBlock);
    if(isPromptStep){
        ++processedPromptTokens;
    }else{
        ++producedOutputTokens;
    }
    std::size_t tokensWrittenInBlock = (globalTokenIdx % tokensPerBlock) + 1;
    if(tokensWrittenInBlock == tokensPerBlock){
        std::vector<std::string> fullKey = currentSequenceUpToToken(globalTokenIdx);
        gpu.assignPrefixToBlock(memoryBlocks[blockOrdinal], fullKey, model.getModelId());
    }
}

std::string GenerativeRequest::getOutput() const{
    std::string out;
    std::size_t count = std::min(producedOutputTokens, maxOutputTokens);
    for(std::size_t i = 0; i < count && i < outputTokens.size(); ++i){
        if(i > 0){
            out += " ";
        }
        out += outputTokens[i];
    }
    return out;
}

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt)
    : Request(id, model, admissionCycle, prompt), runningSum(model.getEmbeddingSize(), 0),
      processedTokens(0), usedBlocksCount(0){
}

std::size_t EmbeddingRequest::getNeededMemory(const GPU&) const{
    return 2 * model.getEmbeddingSize();
}

std::size_t EmbeddingRequest::getMaxNeededMemory() const{
    return 2 * model.getEmbeddingSize();
}

std::vector<std::string> EmbeddingRequest::getCacheableTokens() const{
    return std::vector<std::string>();
}

void EmbeddingRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const{
    gpu.addMemoryBlock(*this, slot);
}

Request* EmbeddingRequest::clone(const Model& targetModel) const{
    EmbeddingRequest* copy = new EmbeddingRequest(id, targetModel, admissionCycle, "");
    copy->tokens = tokens;
    copy->memoryBlocks = memoryBlocks;
    copy->reservedBlocks = reservedBlocks;
    copy->runningSum = runningSum;
    copy->processedTokens = processedTokens;
    copy->usedBlocksCount = usedBlocksCount;
    return copy;
}

void EmbeddingRequest::reserveMemory(GPU& gpu){
    std::size_t neededBlocks = gpu.getBlocksForMemory(getNeededMemory(gpu));
    if(neededBlocks > 0){
        gpu.reserve(neededBlocks, *this);
        reservedBlocks += neededBlocks;
        while(memoryBlocks.size() < neededBlocks){
            std::size_t slot = gpu.allocateBlock(*this);
            memoryBlocks.push_back(slot);
            ++usedBlocksCount;
        }
    }
}

std::size_t EmbeddingRequest::getNeedToUnreserve() const{
    return (reservedBlocks > usedBlocksCount) ? (reservedBlocks - usedBlocksCount) : 0;
}

bool EmbeddingRequest::finished() const{
    return processedTokens >= tokens.size();
}

void EmbeddingRequest::act(GPU& gpu){
    if(finished() || memoryBlocks.empty()){
        return;
    }
    std::size_t embSize = model.getEmbeddingSize();
    std::vector<std::string> singleToken(1, tokens[processedTokens]);
    std::size_t curSlot = memoryBlocks[0];
    model.generateTokenEmbedding(singleToken, gpu, curSlot, 0);
    for(std::size_t d = 0; d < embSize; ++d){
        int val = gpu.readFromBlock(curSlot, d);
        runningSum[d] += static_cast<long long>(val);
        if(memoryBlocks.size() > 1){
            gpu.writeToBlock(memoryBlocks[1], d, static_cast<int>(runningSum[d]));
        }
    }
    ++processedTokens;
}

std::string EmbeddingRequest::getOutput() const{
    std::string out = "[";
    std::size_t embSize = model.getEmbeddingSize();
    long long denom = (processedTokens > 0) ? static_cast<long long>(processedTokens) : 1;
    for(std::size_t d = 0; d < embSize; ++d){
        if(d > 0){
            out += ", ";
        }
        int meanVal = static_cast<int>(runningSum[d] / denom);
        out += std::to_string(meanVal);
    }
    out += "]";
    return out;
}
