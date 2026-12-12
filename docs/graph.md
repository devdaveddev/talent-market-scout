# Graph

Regenerate with `uv run python -c "from scout.graph import mermaid; print(mermaid())"`.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	clarify(clarify)
	plan(plan)
	review_plan(review_plan)
	scout(scout)
	tools(tools)
	assess(assess)
	broaden(broaden)
	prepare_analysis(prepare_analysis)
	analyse_batch(analyse_batch)
	merge(merge)
	write_brief(write_brief)
	remember(remember)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> merge;
	assess -.-> broaden;
	assess -.-> prepare_analysis;
	broaden --> scout;
	clarify --> intake;
	intake -.-> clarify;
	intake -.-> plan;
	intake -.-> write_brief;
	merge --> write_brief;
	plan -.-> review_plan;
	plan -.-> scout;
	prepare_analysis -.-> analyse_batch;
	prepare_analysis -.-> merge;
	review_plan -.-> scout;
	scout -.-> assess;
	scout -.-> tools;
	tools --> scout;
	write_brief --> remember;
	remember --> __end__;
	review_plan -.-> review_plan;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
