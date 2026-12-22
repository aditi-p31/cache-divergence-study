// Controlled two-sequence CPU scheduler for llama.cpp build 12138.
// Run through capture.py. Logs are private, including token IDs and the GGUF path.
#include <llama.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
const auto epoch = Clock::now();
constexpr int limit = 8;

long long elapsed() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - epoch).count();
}
void check(bool condition, const char *why) {
    if (!condition) throw std::runtime_error(why);
}
void print(const Tokens &ids) {
    for (auto id : ids) std::cout << ' ' << id;
    std::cout << '\n';
}
Tokens prompt(const llama_vocab *vocab, int which) {
    std::string mark = which ? "green" : "red";
    std::string text = "<|im_start|>system\nCopy each word in the message exactly as entered. "
                       "Keep every repetition and separate words with a single space.<|im_end|>\n"
                       "<|im_start|>user\n";
    for (int i=0; i<20; ++i) text += (i ? " " : "") + mark;
    text += "<|im_end|>\n<|im_start|>assistant\n";
    Tokens ids(256);
    int n = llama_tokenize(vocab, text.c_str(), int(text.size()), ids.data(), int(ids.size()), false, true);
    check(n > 16 && n <= int(ids.size()), "prompt length");
    ids.resize(n);
    return ids;
}
struct Job {
    const char *id;
    Tokens input, output;
    int pos = 0;
    int row = -1;
};

int main(int argc, char **argv) try {
    check(argc == 8, "GGUF schedule direction prefix ubatch attempt0 attempt1");
    std::string schedule(argv[2]);
    check(schedule=="serial" || schedule=="shared" || schedule=="split" || schedule=="plan", "schedule");
    int reverse = std::stoi(argv[3]), seed = std::stoi(argv[4]), capacity = std::stoi(argv[5]);
    check((reverse==0 || reverse==1) && (seed==0 || seed==16) && (capacity==512 || capacity==1), "settings");
    Dl_info loaded{};
    check(dladdr(reinterpret_cast<void *>(llama_decode), &loaded) && loaded.dli_fname, "library path");
    check(std::strcmp(llama_version(),"0.9.0-dev")==0, "library version");
    std::cout << "library " << loaded.dli_fname << "\n";
    llama_log_set([](enum ggml_log_level, const char *msg, void *) { std::fputs(msg, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model, "load");
    auto *vocab = llama_model_get_vocab(model);
    const int dictionary = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 512;
    cp.n_ubatch = capacity;
    cp.n_seq_max = 2;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.kv_unified = true;
    cp.op_offload = cp.offload_kqv = false;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "context");
    check(llama_n_ctx(ctx)==cp.n_ctx && llama_n_batch(ctx)==cp.n_batch &&
          llama_n_ubatch(ctx)==cp.n_ubatch && llama_n_seq_max(ctx)==cp.n_seq_max, "effective limits");
    auto mem = llama_get_memory(ctx);
    check(mem, "no KV");
    std::array<Job,2> jobs = {{
        {argv[6], prompt(vocab, reverse), {}},
        {argv[7], prompt(vocab, 1-reverse), {}}
    }};
    check(jobs[0].input != jobs[1].input, "duplicate prompts");
    check(std::equal(jobs[0].input.begin(),jobs[0].input.begin()+16,jobs[1].input.begin()), "different prefix");
    llama_batch b = llama_batch_init(cp.n_batch,0,1);
    auto verify = [&](int i) {
        int n = jobs[i].pos;
        check(llama_memory_seq_pos_min(mem,i)==(n?0:-1) && llama_memory_seq_pos_max(mem,i)==n-1, "KV extent");
    };
    for (int i : {0,1}) {
        verify(i);
        std::cout << "input " << i << " " << jobs[i].id;
        print(jobs[i].input);
    }
    int call = 0;
    auto tick = [&](std::initializer_list<int> group, bool warm) {
        b.n_tokens = 0;
        for (int i:group) {
            auto &j = jobs[i];
            verify(i);
            const bool prefill = j.output.empty();
            int n = warm ? seed : prefill ? int(j.input.size())-j.pos : 1;
            check(n>0 && b.n_tokens+n<=int(cp.n_batch), "token capacity");
            for (int t=0; t<n; ++t) {
                int row = b.n_tokens++;
                b.token[row] = prefill ? j.input.at(j.pos) : j.output.back();
                b.pos[row] = j.pos++;
                b.n_seq_id[row] = 1;
                b.seq_id[row][0] = i;
                b.logits[row] = !warm && t==n-1;
                j.row = row;
            }
        }
        std::fprintf(stderr,"\nBEGIN_DECODE %d\n",++call);
        auto t0 = elapsed();
        int status = llama_decode(ctx,b);
        check(status==0, "nonzero decode status");
        llama_synchronize(ctx);
        auto t1 = elapsed();
        std::fprintf(stderr,"\nEND_DECODE %d\n",call);
        std::cout << (warm?"seed":"batch") << " " << call << " " << t0 << " " << t1;
        for (int k=0;k<b.n_tokens;++k) {
            check(b.n_seq_id[k]==1, "sequence count");
            std::cout << " " << b.seq_id[k][0] << ":" << b.pos[k] << ":" << b.token[k] << ":" << int(b.logits[k]);
        }
        std::cout << '\n';
        for (int i : group) {
            verify(i);
            if (warm) continue;
            auto &j = jobs[i];
            auto *scores = llama_get_logits_ith(ctx,j.row);
            check(scores,"missing logits");
            int best=0;
            for (int t=0;t<dictionary;++t) {
                check(std::isfinite(scores[t]),"nonfinite logit");
                if (scores[t]>scores[best]) best=t;
            }
            check(!llama_vocab_is_eog(vocab,best),"unexpected early end");
            j.output.push_back(best);
            std::cout << "sample " << i << " " << elapsed() << " " << best << "\n";
        }
    };
    auto start = [&](int i) {
        verify(i);
        check(jobs[i].pos==seed,"unexpected cached count");
        std::cout << "start " << i << " " << elapsed() << " " << jobs[i].pos << "\n";
    };
    auto finish = [&](int i) {
        verify(i);
        std::cout << "finish " << i << " " << elapsed();
        print(jobs[i].output);
    };
    if (seed && schedule!="plan") tick({0,1},true);
    if (schedule=="serial") {
        for (int i : {0,1}) {
            start(i);
            for (int t=0;t<limit;++t) tick({i},false);
            finish(i);
        }
    } else if (schedule!="plan") {
        start(0);
        start(1);
        for (int t=0;t<limit;++t) {
            if (schedule=="shared") tick({0,1},false);
            else { tick({0},false); tick({1},false); }
        }
        finish(0);
        finish(1);
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::cout << "done\n";
    return 0;
} catch (const std::exception &err) {
    std::fprintf(stderr, "Experiment stopped (%s)\n",err.what());
    return 1;
}
