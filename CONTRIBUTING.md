# Contributing

## Reporting bugs

If you experience bugs or general issues with **singler**, please have a look on the [issue tracker](https://github.com/SingleR-inc/singler-py/issues).
If you don't see anything useful there, please feel free to fire an issue report.

:::{tip}
Please don't forget to include the closed issues in your search.
Sometimes a solution was already reported, and the problem is considered solved.
:::

New bug reports should include information about your programming environment (e.g., operating system, Python version) and steps to reproduce the problem.
Please try also to simplify the reproduction steps to a very minimal example that still illustrates the problem you are facing.
By removing other factors, you help us to identify the root cause of the issue.

## Feature suggestions 

If you have a feature suggestion, you can make a request on the [issue tracker](https://github.com/SingleR-inc/singler-py/issues).

We welcome [pull requests](https://github.com/SingleR-inc/singler-py/pulls) to implement new features, if you are comfortable doing so.
However, it is still recommended to start by posting an issue about the feature before writing any code.
This starts a discussion on the subject that often provides additional considerations and avoids unnecessary work.

## Maintainer notes 

Use the following invocation to install the package without recompiling all of the source code:

```console
python3 -m pip install --no-build-isolation --config-settings=build-dir=skbuild .
```

Otherwise, the location of the required headers will change on every `pip` call.
This forces Cmake to rebuild all binaries, even if the build directory is made persistent.

To publish a new version of **singler** to PyPi, bump the version in the `pyproject.toml`.
This will automatically trigger the creation of a new Git tag named after the version number.
