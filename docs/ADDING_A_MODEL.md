# Adding a larger local model

The engine never touches a tensor. It passes token ids and block numbers to a back end, and the back end does the rest. To serve another model, write one class with the members listed in [`backends/base.py`](../src/agentserve/backends/base.py).

| Member | What it must do |
| --- | --- |
| `name`, `max_context` | Identify the model and its longest sequence. |
| `prepare(num_blocks, block_size)` | Allocate the keys and values. A flat tensor per layer of shape `[num_blocks * block_size, heads, head_dim]` is enough. |
| `bytes_per_block()` | Size of one block over all layers. |
| `forward(batch)` | For every slice, compute its new tokens, write their keys and values to `blocks`, and return the next token, or `None` when `choice` is `None`. |
| `plain_next(tokens, choice)` | The next token from an ordinary forward pass, with no cache. The tests compare everything with it. |

Then start the server with the class, or any function that returns an instance:

```bash
uv run agent-serve serve --backend my_package.my_model:MyBackend --blocks 2048
```

`GPTBackend` in [`backends/gpt.py`](../src/agentserve/backends/gpt.py) is a complete example in about 250 lines.

## Things to get right

- **Positions come from the slice.** Use `start`, not a counter. A preempted request starts again from an earlier position.
- **A block can belong to several requests.** Only write the positions you were given. The engine never asks two requests to write to the same slot.
- **Tokens and chat format.** `ChatFormat` uses the tokenizer and layout of the 3.4M model. Another model needs its own tokenizer and template. Keep the rule that a longer conversation starts with exactly the tokens of the shorter one. Otherwise nothing can be reused.
- **Check it.** `token_agreement` in [`exactness.py`](../src/agentserve/exactness.py) runs every policy with little memory and counts replies that differ from plain decoding. A larger model has smaller gaps between its best tokens in places, so a few replies may differ for the reason explained in the README. Look at the gap before you call it a bug.

Expect the balance to change. On the 3.4M model a pass over 100 tokens takes only about twice as long as a pass over one token (`results/cost_model.json`). On a large model prompt tokens are the main cost, so the same saving in tokens is worth more time.
