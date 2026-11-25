# Route validation belongs to the network and tunnel budget

**Status** Accepted

Pointer previews, line replacement and agent plans share validation rules. Locating
the implementations inside the command dispatcher required the network and terrain
modules to import their caller.

`Network` owns validation of a line edit. `TunnelBudget` checks the required crossings
against its stock using the same line and track geometry checks. The public
`game::commands::validate_line_edit` and `validate_tunnel_budget` functions forward
to those implementations. The dispatcher retains sequential staging, publication and
rejection reporting for complete plans.

The command, terrain and replay tests exercise atomic rejection, occupied old rails
and compatibility between human and agent edits.
