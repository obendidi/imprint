# Facts and memory

**Anything that must be exact, current or deletable goes in the fact ledger, not in the soul.** On each message, Imprint finds the 3 most relevant facts and adds them to the prompt under "Verified facts from local Fact Ledger".

## Why facts stay out of the weights

Weights are good at habits and bad at exact details. Training a date into a model blurs it, and there is no reliable way to make a model forget one fact. Research on editing facts directly into weights reports accuracy dropping from 96.8% to 38.5% under realistic tests, and collapsing after about 1,000 edits (see [Research background](../research-synthesis.md)).

So Imprint keeps two rules:

- The soul learns *how* to answer, so keep facts out of the example replies you train it on.
- The ledger supplies *what* is true, at question time, where it can be checked and deleted.

## Add, find and delete facts

In the *Fact ledger* tab, enter a category, a title and the content, then click *Add fact*. Delete a fact with its delete button.

![The fact ledger with four stored facts](../assets/fact-ledger.png)

Through the API:

```bash
# add
curl -X POST http://127.0.0.1:8765/api/facts \
  -H 'Content-Type: application/json' \
  -d '{"category": "person", "title": "Sara (sister)", "content": "Birthday 14 March. Lives in Lyon. Vegetarian."}'

# list
curl http://127.0.0.1:8765/api/facts

# delete fact 7
curl -X DELETE http://127.0.0.1:8765/api/facts/7
```

Categories are free text. The code suggests `person`, `project`, `date`, `preference` and `constraint`; anything else, like `lore`, also works.

## How facts are picked

The app scores every fact against your message with BM25, a keyword-relevance formula that rewards rare shared words. The category, title and content are all searched. The top 3 positive matches go into the prompt, and the chat shows them as chips under the reply.

Because the match is by keyword:

- **Put the words you'd ask with in the title.** "Sara (sister)" matches "what's my sister's birthday" better than "Family 1".
- **One fact per entry.** Smaller entries rank more precisely and are easier to delete.
- **Keyword search in the app does not match synonyms or other languages.** The research pipeline's multimodal ledger adds embedding search, which handled 2 of 2 cross-language queries and 2 of 4 image queries in the blind test.

## Turning the ledger off

Uncheck *Use facts from the ledger* in chat, or send `"use_ledger": false` to `POST /api/chat`, to answer without facts. Do this to check what the soul does on its own: in one local check, a retrieved fact in the prompt turned the trained voice's reply into a checklist, while the same question without the fact got the trained voice.

## Export

**Download workbench JSON backup** under **Lab** (or `GET /api/export/soul`) returns your profile, all facts, all corrections, and any experimental 1 KB hub vector as JSON. Trained `.soul` cartridges are exported separately from **Souls** or `imprint export`. See [Several voices and blending](voices.md).
