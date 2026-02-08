Using `uv` for package management
--------------------------------------

What is uv
^^^^^^^^^^^^^^^^^^^^^^^^^^

`uv <https://docs.astral.sh/uv/>`_ is a package management tool for Python.

Among other things, it provides a nice way to:

- Manage dependencies
- Publish packages
- Set up and use virtual environments

Effectively, it is a command line utility (similar to ``pip``) that is a bit more convenient and allows more customization.

Why do we want to use it
^^^^^^^^^^^^^^^^^^^^^^^^^^

1. To improve our dependency management, which is used to be all over the place. We have several ``requirements.txt`` files that get imported into ``setup.py`` and parsed depending on the extra arguments passed to ``pip install``. ``uv`` handles this much more elegantly through a ``pyproject.toml`` file that defines the dependency configuration very explicitly in a simple data format.
2. Reproducible development virtual environments means that everyone is using the exact same dependencies, without conflicts. This also improves our packaging and release flow.

How to install it?
^^^^^^^^^^^^^^^^^^^^^^^^^^

We provide custom installation instructions and an installation script in the development guide. You can also refer to the uv documentation for `installation <https://docs.astral.sh/uv/getting-started/installation/>`_ and `project workflows <https://docs.astral.sh/uv/guides/projects/>`_.


Usage Examples
^^^^^^^^^^^^^^^^^^^^^^^^^^

To add uv to a project
""""""""""""""""""""""""""""

To initialize a new basic project with uv configured, run:

.. code-block:: bash

   uv init uv-demo

To add uv to an existing project, ``cd`` to the project directory and run:

.. code-block:: bash

   uv init

Configuring dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^

The dependency configuration is in the editable file called ``pyproject.toml``. Here you can specify whatever dependencies you want in your project, their versions, and even different levels of dependencies (e.g., ``dev``).

To add a dependency to the project (e.g., ``numpy``), run:

.. code-block:: bash

   uv add numpy

You can then verify that it was added to the ``[project.dependencies]`` section of ``pyproject.toml``.

For many more options on dependency specification, see `here <https://docs.astral.sh/uv/concepts/projects/dependencies/>`_.

Virtual environments
^^^^^^^^^^^^^^^^^^^^^^^^^^

Now that the project has had uv configured and the correct dependencies are specified, we can use uv to run our scripts/shell commands from a virtual environment without much effort. There are a few ways to do this:

**uv run**: One way is to precede any shell command you’d normally run with ``uv run``. For example, if you want to run ``python tidy_script.py`` from the virtual environment set up by uv, you’d do:

.. code-block:: bash

   uv run python tidy3d_script.py

If you want to work in an activated shell session:

.. code-block:: bash

   source .venv/bin/activate

Then run your commands. To deactivate the environment, run ``deactivate``.

There are many more options explained in the `uv project documentation <https://docs.astral.sh/uv/guides/projects/>`_.

Publishing Package
^^^^^^^^^^^^^^^^^^^^^^^^^^

To upload the package to PyPI:

.. code-block:: bash

   uv build

   uv publish

Note that some `configuration <https://docs.astral.sh/uv/guides/publish/>`_ must be set up before this works.
