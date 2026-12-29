# Variable map

An interactive page showing how the quantities in the model depend on each other: which temperature sets which resonance, and which equation connects them.

## Open it

From the repository root, build the source index once (14 MB, not stored on GitHub), then start a local server:

```sh
python3 tools/gen_derivation_sources.py
```

```sh
python3 -m http.server 8010 --bind 127.0.0.1 --directory docs/reference/variables
```

Open [http://127.0.0.1:8010](http://127.0.0.1:8010/). If the run viewer is already open, choose **Math & physics** there instead.

## What it shows

| View | Use it to |
| --- | --- |
| **Physical overview** | See the feedback loop of light, heat and resonance. Click a quantity for its equation, symbols, units and assumptions. |
| **Stored values** | Search every value the program keeps, including numerical ones with no physical meaning. Each is labelled as physical or programming. |
| **Derivation** | Follow one quantity back to the constants and settings it comes from. |

Arrows mean "influences". They do not show timing, sign or size.

## Files

| File | Contents | Edit by hand? |
| --- | --- | --- |
| `data.json`, `symbols.json` | Every variable and its typeset symbol | No. Run `.venv/bin/python tools/gen_variable_map.py` |
| `source-index.json` | Where each equation is in the source | No. Run `python3 tools/gen_derivation_sources.py` |
| `physics.js`, `derivations.js` | The physical definitions and equations | Yes |
| Other `.js` files, `index.html`, `style.css` | Layout, search and navigation | Yes |

The same information as a text table: [variables](../VARIABLES.md)
