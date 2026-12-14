"""Single switch for landing release-workflow contract changes in order.

CI Preflight executes the workflow contract tests from the protected base
branch against the candidate tree (``FORGE3D_CI_CONTRACT_ROOT``). A workflow
change therefore lands in two steps:

1. Contracts first, with ``ACCEPT_LEGACY_RELEASE_WORKFLOW = False``: every
   migrated contract accepts both the current and the proposed workflow
   structure and asserts equivalent safety for each. New scripts and
   composite actions (``.github/actions``) land here too; no current
   workflow uses them yet.
2. The workflow change, with the switch back to ``False``: the obsolete
   alternative is rejected again.

``scripts/check_contract_migration.py`` builds the phase-one tree and proves
both directions.
"""
ACCEPT_LEGACY_RELEASE_WORKFLOW = False
