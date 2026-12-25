# Design notes

## The question behind the project

A chat user sends a message and goes away for a while. An agent sends the same conversation again and again, a little longer each time, with a pause of a second or two while a tool runs. Sometimes it splits into several subagents that all start from the same text. How much does a server gain by knowing this, and who pays for it?

## One kind of work

The engine has no separate modes for prompts, replies and recovery. A job has a list of tokens and a number that says how many of them are already in the cache. A pass computes some of the rest. A prompt is a job with many tokens left, a reply is a job with one token left, and a preempted job is a job whose number went back to zero. This removed most of the special cases.

## Blocks have three states

A block is free, idle or in use. Idle means nobody uses it but the prefix tree still knows what is in it. A running request, or a hold on a paused agent, makes it in use. All other rules follow:

- Only idle blocks can be evicted.
- When a request stores a prefix that the tree already has, it switches to the tree's blocks and drops its own copies. So a block in use always has all earlier blocks of its prefix in use too, and every idle block can really be evicted. The property tests check this after every pass.

## Radix tree or hash table

vLLM finds shared blocks by hashing each block together with everything before it. SGLang keeps a radix tree. A hash table is simpler and does the same job. I used the tree because it shows which prefix a block belongs to and because evicting from the leaves is natural. Two details come from vLLM: only full blocks are shared, and eviction starts at the end of a prefix.

## What happens when memory runs out

1. Idle blocks are evicted, least recently used first.
2. For a running request, holds on paused agents are given up next.
3. If that is not enough, the newest request is preempted. Its blocks go to the tree, so it may get some of them back. It is computed again rather than copied to other memory, because there is no slower memory to copy to on this machine.

The oldest running request is never the victim while others run, and a request that could not fit alone is refused at the door. Together these two rules mean there is always progress.

A new request waits until its whole prompt fits. Nobody may overtake it for memory. Otherwise a stream of short requests could keep a long one waiting forever.

## Hard and soft holds

A hard hold reserves the memory of a paused agent until its tool is done or the time is up. This is the obvious design, and it makes other users wait for memory that nobody is using. A soft hold only protects the cache from ordinary eviction. If a waiting request needs the memory, the oldest hold is given up. The first version gave up all holds even when that was still not enough; now it checks first.

If nothing at all is running, a hard hold is broken too. An idle server that keeps users waiting helps nobody.

## A fake model that can catch bugs

The fake model stores token ids in the blocks where a real model stores keys and values. Its next token is a checksum of everything it reads back. If the engine passes a wrong, old or overwritten block, the reply changes. That makes it a real test of the cache and not only of the scheduler. `scripts/planted_bugs.py` puts nine typical mistakes into a copy of the code, one at a time, and checks that the tests fail.

## Simulated time, real counts

Agent pauses are seconds long, so a real-time experiment with 20 seeds, three kinds of traffic and six policies would take most of a day. The simulation uses the same engine code with a clock that jumps. The cost of a pass was measured on the real model. The clock only decides who overlaps with whom; tokens, passes and blocks are counted.

### Why the cost of a pass was measured twice

The machine was shared with other programs during all measurements. The first attempt timed one shape of pass after another while the load average was falling from 116. The shapes timed first looked up to three times as slow as the same shapes timed later, and the fit was poor (R² 0.35, `results/cost_model_first_attempt.json`). The second attempt times the shapes in a new random order each round and fits the fastest time of each shape (R² 0.65, `results/cost_model.json`). That is still a rough fit, so the simulated milliseconds are rough too.

I decided to redo it from the timings alone, before any reported run. The reported sweeps used the second fit from the start.

### What was chosen after seeing results

Traffic rates, memory sizes and the hold time of 4 seconds were set and then checked on seeds 0 to 4, with a made-up clock of 5 ms per pass. After that I changed one thing in the engine: a soft hold is only given up when that frees enough memory. On the development seeds the change made almost no difference. Before the final run I also saw a few trial runs on seed 100, which is one of the 20 reported seeds, while checking that the scripts worked. Nothing was changed because of them, and nothing was changed after the reported sweeps.

## What I would do next

- Predict how long a tool will take, from its name, and hold only for the fast ones. Continuum does this.
- Order waiting requests by how much of their prompt is cached, as SGLang does, and measure who starves.
- Put a larger model behind the same interface, where prompt tokens cost real time.
- Move held caches to disk or compress them. The memory chart shows that most of the cache belongs to agents that are doing nothing.
