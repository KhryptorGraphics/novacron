# templates (library, not wired into the server)

No NovaCron binary imports this package. The api-server creates VMs from an
image path or URL and cloud-init settings, without templates.

`TemplateManager` (`template_manager.go`) keeps VM templates, their versions
and provisioning requests in memory: create, update, clone, publish and
deprecate templates, list them per tenant, and track a provisioning request
from pending to complete. Nothing is persisted, no disk image is copied and
no VM is created; there are no tests.
