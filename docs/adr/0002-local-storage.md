# File operations shared by storage owners

**Status** Accepted

Desktop session saves and preferences need the same configuration directory and
recovery operation. Both plugins use the private `platform::local_files` module.
The directory precedence is `MINIMETRO_CONFIG_DIR`, then the Mini Metro directory
under `XDG_CONFIG_HOME`, then the Mini Metro directory under `HOME/.config`.
The shared writer creates an exclusive temporary file beside the destination, syncs its
contents, and publishes it by rename. On Unix it also syncs the parent directory after
publication and removal. Recovery syncs the archive entry before unlinking the original
and syncs again after removal. Each plugin owns its filename, format, retries and notifications.

Training run metadata and checkpoint commits share `artifacts.atomic` for atomic JSON
publication and directory synchronization. `RunStore` retains its lazy checkpoint import.
The checkpoint store owns the order of durable publication and the authority of
`commit.json`. Existing imports of the write helpers from `artifacts.store` remain valid.

The preference and session tests exercise explicit recovery. The agent tests exercise
interruption around commit publication, digest verification and recovery of committed logs.
