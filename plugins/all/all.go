// Package all registers every built-in plugin. Only magpie's main imports
// it: core never imports a plugin, and a plugin never imports another.
package all

import (
	_ "github.com/CleoCheng/magpie/plugins/budget"
	_ "github.com/CleoCheng/magpie/plugins/gateway"
	_ "github.com/CleoCheng/magpie/plugins/groups"
	_ "github.com/CleoCheng/magpie/plugins/library"
	_ "github.com/CleoCheng/magpie/plugins/middleware"
	_ "github.com/CleoCheng/magpie/plugins/otel"
	_ "github.com/CleoCheng/magpie/plugins/redact"
	_ "github.com/CleoCheng/magpie/plugins/rotation"
	_ "github.com/CleoCheng/magpie/plugins/routing"
	_ "github.com/CleoCheng/magpie/plugins/search"
	_ "github.com/CleoCheng/magpie/plugins/sessions"
	_ "github.com/CleoCheng/magpie/plugins/tools"
	_ "github.com/CleoCheng/magpie/plugins/usage"
	_ "github.com/CleoCheng/magpie/plugins/warmups"
)
