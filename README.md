# agent-serve

A small inference server, written to be read, that measures how batching, prefix reuse and cache holding behave when the users are agents instead of people.

## What I found

Every table and number below says where it comes from. *Simulated clock, fake model* means the real scheduler and cache with a stand-in for the network: tokens, passes and blocks are counted exactly, and milliseconds are simulated. *Real 3.4M model* means the trained network did the work.

Prefix reuse is worth much more to agents than to chat. On the simulated clock with the fake model, when memory is short it saves 62% of the prompt work for agents and 22% for chat, and the saving grows with memory.

<!-- table:saving -->
*Simulated clock, fake model. Counts are exact; milliseconds are simulated.*

| Traffic | Memory | Prefix reuse saves | Soft hold saves on top |
| --- | --- | --- | --- |
| agents | tight | 62% (62 to 63) | 12% (11 to 13) |
| agents | medium | 76% (75 to 77) | 27% (26 to 28) |
| agents | ample | 85% (85 to 86) | 0% (0 to 0) |
| chat | tight | 22% (22 to 23) | same by design |
| chat | medium | 33% (32 to 34) | same by design |
| chat | ample | 65% (64 to 66) | same by design |
| mixed | tight | 57% (56 to 58) | 19% (18 to 20) |
| mixed | medium | 70% (69 to 71) | 15% (13 to 17) |
| mixed | ample | 82% (81 to 82) | 0% (0 to 0) |
<!-- end -->

Holding an agent's cache while it waits for a tool helps a little, as long as the hold gives way. A soft hold saves another 12% to 27% for agents when memory is limited, and nothing when there is room for everything. A hard hold reserves the memory and saves slightly more tokens, but it makes everyone wait, including people who are only chatting:

<!-- table:mixed-tight -->
*Simulated clock, fake model. Counts are exact; milliseconds are simulated.*

| Policy | Prompt tokens computed | Cache hits (%) | Passes | First token, slowest 5% of agent requests (simulated ms) | First token, slowest 5% of chat requests (simulated ms) |
| --- | --- | --- | --- | --- | --- |
| one at a time | 86,392 (81,235 to 91,432) | 0 (0 to 0) | 10,329 (9,864 to 10,780) | 86.7 (81.0 to 92.6) | 69.5 (64.1 to 75.4) |
| static batches | 86,432 (81,305 to 91,478) | 0 (0 to 0) | 9,252 (8,869 to 9,632) | 44.1 (41.0 to 47.0) | 47.2 (43.7 to 50.6) |
| continuous | 86,516 (81,348 to 91,544) | 0 (0 to 0) | 8,333 (8,028 to 8,628) | 18.6 (18.3 to 19.1) | 8.0 (7.9 to 8.2) |
| prefix reuse | 37,494 (35,143 to 39,856) | 57 (56 to 57) | 8,182 (7,873 to 8,480) | 7.4 (7.3 to 7.4) | 7.5 (7.4 to 7.5) |
| hold | 29,653 (27,725 to 31,571) | 66 (65 to 67) | 8,457 (8,106 to 8,783) | 19.8 (15.8 to 24.1) | 18.4 (14.3 to 22.8) |
| soft hold | 30,490 (28,436 to 32,534) | 65 (64 to 66) | 8,174 (7,865 to 8,469) | 6.7 (6.4 to 6.9) | 7.5 (7.4 to 7.5) |
<!-- end -->

In that table, with a hard hold, paused agents hold 44% of the memory on average while running requests use 4%.

The saving is larger on recorded agent runs. 36 runs of a coding agent sent 505,284 prompt tokens. With memory for about five conversations, prefix reuse computed 42,132 of them, and holding brought that to 30,420. This used the simulated clock and the fake model, the agents were scripted, and the length of their shared system prompt was not recorded, so I assumed 1,845 tokens.

The replies do not change. On the real 3.4M model, all 1,596 replies under six policies were equal to plain decoding of one request at a time. So were another 300 with very little memory, where requests were stopped and restarted up to 24 times per policy.

### What did not help

- Reuse does not mean fewer passes, because passes depend on the length of the replies. In the table above they fall by only 2%. On the recorded runs they rose from 2,016 to 4,668, because requests finish quickly and share fewer passes.
- So on a small model the time saved is modest. Over HTTP on the real model, soft hold with reuse computed 17,861 prompt tokens instead of 78,765. The median request took 29 ms instead of 41 ms, but the slowest 5% took 71 ms instead of 74 ms. That is one run of each, so treat the times as a hint.
- My own idea for subagents was not worth much. When several subagents arrive together, the server lets one compute the shared prefix while the others wait. That saved 2% to 4% of the prompt tokens, and with 2 or 4 subagents it made the slowest requests slower. Subagents start from their parent's conversation, which is usually cached already. (Simulated clock, fake model.)
- Sending a reply back as text instead of token ids hardly mattered. I expected new token boundaries to break the reuse. On the real model it cost nothing for agents and 23 more prompt tokens out of 1,631 for chat.
- Holding for longer than about 4 seconds adds little, because most simulated tools have answered by then.

All tables with intervals are in [results/RESULTS.md](results/RESULTS.md). For a picture of one real minute, open [docs/timeline.html](docs/timeline.html) in a browser. It is drawn from the server's own log.

## Quick start

You need [uv](https://docs.astral.sh/uv/). Nothing is downloaded except Python packages.

```bash
make setup
make demo     # one agent over HTTP, then all policies side by side
make serve    # OpenAI-compatible, on http://127.0.0.1:8755
```

The table at the end of the demo uses a fake model and a made-up, slower clock (5 ms per pass), so its waiting times do not match the tables above.

```bash
curl http://127.0.0.1:8755/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Change 40 usd into eur."}],
  "tools": [{"type": "function", "function": {"name": "calculate"}},
            {"type": "function", "function": {"name": "convert_currency"}}],
  "prompt_cache_key": "my-agent"
}'
```

The model is a 3.4M-parameter GPT that I trained from scratch in [gpt-from-scratch-toolcalling](https://github.com/alpeshrocks/gpt-from-scratch-toolcalling). Its weights are not in this repository. The server looks for them in `../gpt-from-scratch-toolcalling/runs` or at `AGENT_SERVE_WEIGHTS`. Without them it starts with a fake model, which is enough for the demo, the tests and every simulated result.

To serve a larger local model, see [docs/ADDING_A_MODEL.md](docs/ADDING_A_MODEL.md).

## How it works

```mermaid
flowchart LR
    C[Agents and people] -->|HTTP| A[OpenAI-compatible server]
    A --> Q[Queue]
    Q -->|enough blocks?| S[Scheduler: one decision per pass]
    S -->|tokens and block numbers| M[Model back end]
    M -->|next tokens| S
    S <--> T[Radix tree: which prefix is in which block]
    T <--> P[Block pool with reference counts]
    S -->|agent paused for a tool| H[Hold on its blocks]
    H --> P
```

The scheduler decides again on every pass, and requests join and leave between passes. Replies in progress go first, then prompt chunks, up to 128 tokens per pass.

Memory is cut into blocks of 8 tokens. Requests with the same beginning point at the same blocks, and a block is evicted only when nobody uses it. Finished conversations stay in a radix tree, where the next turn of an agent finds its own prefix, and so does a subagent that starts from its parent's conversation.

A request waits until its prompt fits. If memory runs out later, the newest request is stopped and computed again.

When a reply is a tool call, the agent will be back. A hard hold reserves its blocks for up to 4 seconds. A soft hold keeps them too, but gives them up when a waiting request needs the memory.

The core is [engine.py](src/agentserve/engine.py), [radix.py](src/agentserve/radix.py) and [blocks.py](src/agentserve/blocks.py), about 600 lines together. [DESIGN.md](DESIGN.md) explains the choices.

## How it was tested

- Property tests send random mixes of requests through every policy with random memory and batch sizes. Each reply must equal the reply of a request that runs alone with no cache, and after every pass the tests check who owns each block.
- The fake model notices mistakes. It stores token ids where a real model stores keys and values, and its next token is a checksum of what it reads back, so a wrong or overwritten block changes the reply.
- [scripts/planted_bugs.py](scripts/planted_bugs.py) puts nine typical mistakes into the scheduler, one at a time. The tests caught all nine.
- The network code gives the same logits as gpt-from-scratch-toolcalling, up to rounding. This test and three others need the trained weights and are skipped without them.
- The real model and the fake model gave identical counts in all 12 comparisons, which is why the large sweeps can use the fake one.

The tokens are the same, but the bits are not. A prompt computed through the cache differs from the plain pass by up to 0.000016 in its logits, and the cache is not the reason. PyTorch uses different code for a matrix with one or a few rows than for a larger one, so the additions happen in another order. A single matrix product with random numbers and no model shows the same effect. In 160 test prompts the best token led the second by at least 0.0018, about a hundred times more than the difference. A closer tie could still flip a token, so equal replies are very likely here but not guaranteed.

How the numbers were made:

- Settings were chosen on traffic seeds 0 to 4. Reported sweeps use seeds 100 to 119, or 100 to 109 for the smaller ones. Brackets are 95% bootstrap intervals over seeds. Nothing was changed after the reported sweeps.
- The simulated clock charges 1.8 ms per pass plus 0.02 ms per token. It was fitted to timings of the real model, and the fit is rough (R² 0.65). The first attempt was worse and was redone before any reported run. [DESIGN.md](DESIGN.md) explains why and lists what was changed after seeing results.
- Real timings come from an Apple M3 laptop with 16 GB, on battery, while other programs were running. The two live policies ran one after the other in the same job, and the load average fell from 6.1 to 3.7 between them. Compare them only with each other.

## Limits and failures seen

- The context is only 256 tokens, and real agents carry thousands. The synthetic agents are scaled down to a system prompt of about 70 tokens and three to six short turns, so the percentages are not a forecast for a large model. Only the replay uses realistic lengths, and it runs on the fake model.
- The traffic is invented. Tools take 1.2 seconds in the median and people take 6, which are my assumptions. A soft hold is worth less if tools are slower.
- The model is tiny and makes mistakes. In [docs/demo.txt](docs/demo.txt) it is asked to change 40 usd, calls the tool with an amount of 400, and then says the call failed although the tool returned 36.8 eur. That is the model's error and not the server's: plain decoding without any cache makes the same two mistakes, and a test checks this.
- Experiments fix the length of every reply and ignore the end token, so that all policies do the same work.
- The first soft hold was wasteful. It gave up every held cache even when that was still not enough for the waiting request. Now it checks first. On the development seeds this made almost no difference.
- Not built: cached-prefix-first ordering, several models or devices, moving caches to disk, `stop` strings, more than one tool call per reply, and checking arguments against a schema. A tool call is streamed in one piece at the end.
- There is no sign-in. The server listens on 127.0.0.1 unless you tell it otherwise. The Docker image has not been built.

## Credits

- Orca (Yu et al., OSDI 2022): scheduling per pass instead of per request.
- vLLM and PagedAttention (Kwon et al., SOSP 2023, [paper](https://arxiv.org/abs/2309.06180), [prefix caching docs](https://docs.vllm.ai/en/latest/design/prefix_caching.html)): blocks, reference counts, sharing only full blocks, evicting from the end.
- SGLang and RadixAttention (Zheng et al., 2023, [paper](https://arxiv.org/abs/2312.07104)): the radix tree, evicting leaves, one memory pool for running requests and old cache.
- Sarathi-Serve (Agrawal et al., 2024, [paper](https://arxiv.org/abs/2403.02310)): cutting prompts into chunks so that replies do not stall.
- InferCept (Abhyankar et al., 2024, [paper](https://arxiv.org/abs/2402.01869)) and Continuum (Li et al., 2025, [paper](https://arxiv.org/abs/2511.02230)): keeping an agent's cache during tool calls. Holding with a time limit is Continuum's idea, at a much larger scale.
- [mini-llm-engine](https://github.com/Hunaid98/mini-llm-engine) by Hunaid98: a small engine for Apple Silicon that covers batching, paging and prefix caching with a 1B model. It is a better place to learn about speed. No code was taken from it.
- gpt-from-scratch-toolcalling (same author, MIT): the model, its tokenizer code and the learned merges. The merges come from a TinyStories slice (Eldan and Li, 2023, CDLA-Sharing-1.0) and synthetic tool calls.
- coding-agent-from-scratch (same author, MIT): the recorded runs behind the replay. Only lengths and tool times were kept.

What is new here is small: these known ideas, measured one at a time on agent traffic, with the cost to other users shown next to the gain.

MIT licence.
