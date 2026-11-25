"""env 包导入覆盖测试"""

import mmarl.framework.core.env  # noqa: F401
import mmarl.framework.core.env.plugins  # noqa: F401
import mmarl.framework.core.env.plugins.core  # noqa: F401
import mmarl.framework.core.env.plugins.optional  # noqa: F401
import mmarl.framework.core.env.plugins.core.metrics  # noqa: F401
import mmarl.framework.core.env.plugins.core.events  # noqa: F401
import mmarl.framework.core.env.plugins.core.playbooks  # noqa: F401
