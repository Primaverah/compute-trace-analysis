# Adding your own formats, comparisons and plots

Trace formats, profilers, comparisons (aspects), plots and export formats are plugins. The built-in ones register in the same way as yours:

| To add | Decorate with |
| --- | --- |
| a trace format | `cta.register_adapter` |
| a profiler | `cta.register_profiler` |
| a comparison | `cta.register_aspect` |
| a plot | `cta.register_plot` |
| an export format | `cta.register_writer` |

Then tell CTA where your module is, in your package's `pyproject.toml`:

```toml
[project.entry-points."cta.plugins"]
my_format = "my_package.cta_format"
```

CTA imports your module the first time it looks something up.

The interfaces are documented in [`src/cta/plugins.py`](../src/cta/plugins.py). [`src/cta/table_schemas.py`](../src/cta/table_schemas.py) has the tables that several formats share.
