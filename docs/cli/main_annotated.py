# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# 学习版说明：
# - 本文件是 vllm/entrypoints/cli/main.py 的中文注释副本。
# - 只增加中文注释，不修改原文件的执行逻辑。
# - 原始源码请看：vllm/entrypoints/cli/main.py
#
# 建议阅读顺序：
# 1. maybe_run_omni()：判断是否把入口交给 vLLM Omni。
# 2. main() 前半部分：导入命令模块、初始化环境。
# 3. main() 中间部分：创建参数解析器、注册子命令。
# 4. main() 后半部分：解析参数、校验并分发执行。

"""vLLM CLI 入口文件的中文学习注释版。

CLI = Command Line Interface，命令行接口。
用户在终端输入 vllm serve、vllm bench 等命令时，
安装时生成的 vllm 启动脚本最终会调用这里的 main()。

注意：本文件是学习副本，不是程序实际使用的入口文件。
"""

import importlib.metadata
# Python 标准库：读取已安装 Python 包的元数据。
# 这里用它获取 vLLM 的安装版本，例如用于 vllm --version。

import sys
# Python 标准库：提供与 Python 解释器和运行环境交互的能力。
# 这里主要使用 sys.argv 读取用户在终端输入的命令行参数，
# 使用 sys.exit() 在必要时退出程序。

from importlib.util import find_spec
# find_spec() 用来检查 Python 是否能找到指定模块的导入信息。
# 这里用来检查 vllm_omni 是否可用，而不是直接尝试导入它。

from vllm.logger import configure_logging_from_args, init_logger
# 导入 vLLM 自己封装的日志工具：
# init_logger()：创建当前模块使用的 logger。
# configure_logging_from_args()：根据命令行参数配置日志行为。

logger = init_logger(__name__)
# 创建当前模块的日志对象。
# __name__ 是 Python 内置变量：
# - 直接运行模块时通常是 "__main__"；
# - 被其他模块导入时通常是模块的完整名称。
# 后面可以通过 logger.info()、logger.error() 等方法输出日志。


def maybe_run_omni() -> bool:
    """检查是否需要把 CLI 入口交给 vLLM Omni。

    返回值：
    - True：已经调用 Omni 的入口，普通 vLLM CLI 不再继续初始化。
    - False：没有使用 --omni，普通 vLLM CLI 可以继续执行。

    -> bool 是返回值类型标注，表示这个函数预期返回 bool。
    """

    # sys.argv 保存当前进程的命令行参数。
    # 例如执行：
    #   vllm serve Qwen/Qwen3-8B
    # sys.argv 大致包含：
    #   [".../vllm", "serve", "Qwen/Qwen3-8B"]
    #
    # 如果命令行参数里没有 --omni，就不走 Omni 分支。
    if "--omni" not in sys.argv:
        return False

    # 先检查 vllm_omni 模块是否能被 Python 找到。
    # find_spec() 返回模块的导入规格对象；找不到时返回 None。
    #
    # 这里先检查而不是直接 import，是为了在模块不存在时给出
    # 更明确的错误信息，也避免把导入失败留到后面的导入语句处理。
    spec = find_spec("vllm_omni")

    # 如果 spec 是 None，说明当前 Python 环境找不到 vllm_omni。
    if spec is None:
        # logger.error() 输出错误日志。
        logger.error(
            "--omni flag requires a valid instance of vllm-omni to be installed."
        )

        # sys.exit(1) 终止当前进程，并返回非零退出码。
        # 通常退出码 0 表示正常结束，非零表示发生错误。
        sys.exit(1)

    # 从 vLLM Omni 项目的 CLI 入口模块中导入 main 函数。
    # "as omni_main" 是起别名，避免与当前文件的 main() 混淆。
    # 这条 import 放在分支内部：只有用户真的传入 --omni 时才导入。
    from vllm_omni.entrypoints.cli.main import main as omni_main

    # 记录日志，说明当前 CLI 入口即将委托给 vLLM Omni。
    logger.info("Delegating entrypoint handling to vllm-omni")

    # 调用 Omni 自己的入口函数。
    # 从这里开始，后续命令处理由 vLLM Omni 的 main() 负责。
    omni_main()

    # Omni 入口函数返回后，告诉外层 main()：
    # Omni 分支已经处理过，不需要再执行普通 vLLM CLI 初始化。
    return True


def main():
    """vLLM 命令行程序的主入口。

    主要工作不是直接执行模型推理，而是：
    1. 判断是否交给 Omni；
    2. 导入 CLI 命令模块；
    3. 初始化 CLI 环境；
    4. 创建参数解析器并注册子命令；
    5. 解析用户输入、校验参数、调用对应命令函数。
    """

    # ============================================================
    # 第一部分：检查是否需要交给 vLLM Omni
    # ============================================================

    # 调用上面的 maybe_run_omni()。
    # 如果它返回 True，说明 Omni 已经接管入口，
    # 当前 main() 直接 return，不再执行普通 vLLM CLI 流程。
    if maybe_run_omni():
        return

    # ============================================================
    # 第二部分：延迟导入 CLI 命令模块
    # ============================================================

    # 下面这些 import 特意写在 main() 函数内部，而不是文件最顶部。
    # 这种写法称为 Lazy Import（延迟导入）。
    #
    # Python 首次 import 一个模块时，通常会：
    # 1. 找到模块；
    # 2. 加载模块；
    # 3. 执行模块顶层代码；
    # 4. 将模块对象缓存到 sys.modules。
    #
    # 因此，提前 import 可能触发模块的初始化代码或依赖导入。
    # vLLM 文件顶部的注释明确要求 CLI 模块在 main() 中延迟加载，
    # 以避免某些 eager import（提前导入）造成的问题。
    #
    # 这些模块会在后面组成 CMD_MODULES 列表，再逐个注册命令。

    import vllm.entrypoints.cli.benchmark.main
    # benchmark 命令模块，提供性能测试相关 CLI 命令。

    import vllm.entrypoints.cli.collect_env
    # collect-env 相关命令，用于收集和展示运行环境信息。

    import vllm.entrypoints.cli.download_kernels
    # download-kernels 命令，用于下载预编译的 GPU Kernel。

    import vllm.entrypoints.cli.launch
    # launch 相关命令。

    import vllm.entrypoints.cli.openai
    # OpenAI 兼容 API 相关 CLI 命令。

    import vllm.entrypoints.cli.preload
    # preload 相关命令。

    import vllm.entrypoints.cli.run_batch
    # run-batch 相关命令，用于批量运行请求。

    import vllm.entrypoints.cli.serve
    # serve 命令：启动模型推理服务。
    # 这是我们后续重点追踪的分支。

    import vllm.entrypoints.cli.snapshot
    # snapshot 相关命令。

    # 从公共启动模块中导入两个对象。
    from vllm.entrypoints.common.startup import VLLM_SUBCMD_PARSER_EPILOG, cli_env_setup
    # VLLM_SUBCMD_PARSER_EPILOG：
    #   CLI 帮助信息末尾使用的说明文本模板。
    # cli_env_setup：
    #   CLI 启动阶段执行的环境初始化函数。
    # 具体做了哪些初始化，需要继续进入 startup.py 查看实现。

    # 导入 vLLM 自己封装的参数解析器类。
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    # 它基于 Python 标准库 argparse 扩展。
    # 可以先把它理解为一个负责解析命令行参数的 parser 对象。

    # ============================================================
    # 第三部分：整理所有 CLI 命令模块
    # ============================================================

    # CMD_MODULES 是一个 Python 列表。
    # 列表里的元素是上面 import 得到的“模块对象”，不是字符串。
    #
    # 可以先把它理解成“待注册命令模块清单”。
    # 后面 for 循环会逐个访问模块的 cmd_init()，
    # 让模块创建自己的命令对象，再把这些命令注册到 parser。
    CMD_MODULES = [
        vllm.entrypoints.cli.openai,
        vllm.entrypoints.cli.serve,
        vllm.entrypoints.cli.launch,
        vllm.entrypoints.cli.benchmark.main,
        vllm.entrypoints.cli.collect_env,
        vllm.entrypoints.cli.download_kernels,
        vllm.entrypoints.cli.preload,
        vllm.entrypoints.cli.run_batch,
        vllm.entrypoints.cli.snapshot,
    ]

    # ============================================================
    # 第四部分：初始化 CLI 运行环境
    # ============================================================

    # sys.argv[1:2] 是 Python 切片操作：
    # - sys.argv[0] 通常是启动脚本自身；
    # - sys.argv[1] 是第一个用户参数，也就是子命令；
    # - [1:2] 取出下标 1 到下标 2 之前的元素，结果是一个列表。
    #
    # 例如：
    #   vllm serve Qwen/Qwen3-8B
    # sys.argv[1:2] 的结果是 ["serve"]。
    #
    # 如果第一个子命令不是 snapshot，就执行 cli_env_setup()。
    # snapshot 命令在这里被特殊排除；具体原因要结合 snapshot
    # 命令自己的实现和 startup.py 一起分析，不能仅凭这一行猜测。
    if sys.argv[1:2] != ["snapshot"]:
        cli_env_setup()

    # 尝试执行 Rust 版本的 benchmark 入口。
    # “是否需要执行、如何执行”的具体逻辑封装在该函数内部；
    # 这里仅负责调用它。后续可以单独进入该函数继续追踪。
    vllm.entrypoints.cli.benchmark.main.maybe_exec_rust_bench()

    # ============================================================
    # 第五部分：处理 bench 命令的平台默认值
    # ============================================================

    # 判断是否有至少一个用户参数，并且第一个用户参数是 "bench"。
    #
    # len(sys.argv) > 1：
    #   防止没有任何用户参数时访问 sys.argv[1]。
    # sys.argv[1] == "bench"：
    #   判断用户是否选择 bench 子命令。
    if len(sys.argv) > 1 and sys.argv[1] == "bench":

        # 输出 DEBUG 级别日志，说明检测到了 bench 命令。
        # 日志内容解释了这里为什么需要检查平台：
        # 避免 UnspecifiedPlatform 导致设备类型推断错误。
        logger.debug(
            "Bench command detected, must ensure current platform is not "
            "UnspecifiedPlatform to avoid device type inference error"
        )

        # 在这个分支中才导入平台管理模块。
        from vllm import platforms

        # 检查 vLLM 当前记录的平台是否仍然是 UnspecifiedPlatform
        # （尚未确定具体设备平台）。
        if platforms.current_platform.is_unspecified():

            # 如果平台仍未确定，就导入 CPU 平台实现类。
            from vllm.platforms.cpu import CpuPlatform

            # 将当前平台对象设置为 CPU 平台。
            # 注意：这段代码只在 bench 命令且平台未确定时执行，
            # 不是无条件地把所有 vLLM 推理都切换到 CPU。
            platforms.current_platform = CpuPlatform()

            # 输出 INFO 级别日志，记录这次默认平台切换。
            logger.info(
                "Unspecified platform detected, switching to CPU Platform instead."
            )

    # ============================================================
    # 第六部分：创建命令行参数解析器
    # ============================================================

    # 创建 FlexibleArgumentParser 对象。
    # parser 是后面注册参数、解析用户输入的核心对象。
    parser = FlexibleArgumentParser(
        # description：用户查看帮助信息时显示的程序描述。
        description="vLLM CLI",

        # epilog：帮助信息末尾显示的补充说明。
        # VLLM_SUBCMD_PARSER_EPILOG 是一个字符串模板，
        # .format(subcmd="[subcommand]") 会把模板中的占位内容替换掉。
        epilog=VLLM_SUBCMD_PARSER_EPILOG.format(subcmd="[subcommand]"),
    )

    # 给 parser 添加 -v / --version 选项。
    parser.add_argument(
        "-v",
        "--version",

        # action="version" 表示 argparse 处理该选项时，
        # 自动打印下面提供的版本字符串，然后结束参数解析流程。
        action="version",

        # 从当前 Python 环境已安装的 vllm 包元数据中读取版本号。
        version=importlib.metadata.version("vllm"),
    )

    # 创建“子命令解析器”。
    #
    # vLLM CLI 有多个子命令，例如：
    #   vllm serve ...
    #   vllm bench ...
    #   vllm collect-env ...
    #
    # add_subparsers() 用来管理这些子命令各自的参数定义。
    #
    # required=False：允许用户不提供子命令。
    # dest="subparser"：解析完成后，把子命令名称保存到 args.subparser。
    subparsers = parser.add_subparsers(required=False, dest="subparser")

    # 创建一个空字典，用于保存“命令名称 -> 命令对象”的映射。
    #
    # 例如后面可能出现：
    #   cmds["serve"] = 某个 serve 命令对象
    #
    # 这样解析出用户输入的命令名称后，就可以通过字典找到对应对象。
    cmds = {}

    # ============================================================
    # 第七部分：逐个初始化命令，并注册到参数解析器
    # ============================================================

    # 遍历 CMD_MODULES 列表。
    # 每次循环，cmd_module 就是其中一个模块对象。
    for cmd_module in CMD_MODULES:

        # snapshot 模块有一段特殊初始化逻辑。
        # is 是 Python 的对象身份比较：判断两个变量是否指向同一个对象。
        if cmd_module is vllm.entrypoints.cli.snapshot:

            # 判断用户输入的前两个参数是否恰好是：
            #   ["snapshot", "create"]
            #
            # sys.argv[1:3] 是切片，取第 1、2 两个用户参数。
            # 比较结果是 True 或 False。
            #
            # 将这个结果作为 create_requested 参数传给 snapshot.cmd_init()。
            # 这表示 snapshot create 需要一种特殊的初始化方式。
            new_cmds = cmd_module.cmd_init(
                create_requested=sys.argv[1:3] == ["snapshot", "create"]
            )

        else:
            # 其他命令模块统一调用 cmd_init()。
            #
            # cmd_init() 会初始化当前模块提供的 CLI 命令，
            # 并返回命令对象集合。
            # new_cmds 的具体类型和字段定义，需要继续查看各模块的实现。
            new_cmds = cmd_module.cmd_init()

        # 一个模块可能返回一个或多个命令对象，所以继续遍历。
        for cmd in new_cmds:

            # 调用当前命令对象的 subparser_init()，
            # 把该命令及其参数定义注册到总的子命令解析器 subparsers 中。
            #
            # 例如 serve 模块会在这里注册 serve 命令及其参数。
            #
            # subparser_init() 返回对应的 argparse 子解析器对象；
            # set_defaults() 给这个子解析器设置默认属性：
            #   dispatch_function = cmd.cmd
            #
            # argparse 解析用户命令时，会把这个默认属性放进最终的 args 对象。
            # 因此后面可以通过 args.dispatch_function 找到真正的处理函数。
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)

            # 把命令对象保存到字典中：
            # key   = cmd.name（命令名称，例如 "serve"）
            # value = cmd（对应的命令对象）
            #
            # 后面用 args.subparser 查找命令时会用到这个字典。
            cmds[cmd.name] = cmd

    # ============================================================
    # 第八部分：解析用户在终端输入的参数
    # ============================================================

    # 正式开始解析命令行参数。
    # 不传入参数时，argparse 默认读取 sys.argv。
    #
    # 例如用户输入：
    #   vllm serve Qwen/Qwen3-8B --port 8000
    #
    # parse_args() 会根据前面注册的参数规则解析这些内容，
    # 返回一个 Namespace 对象，这里命名为 args。
    #
    # args 中会保存子命令、模型名称、端口等解析结果，
    # 也会包含前面通过 set_defaults() 绑定的 dispatch_function。
    args = parser.parse_args()

    # ============================================================
    # 第九部分：找到命令对象、配置日志并校验参数
    # ============================================================

    # args.subparser 是前面 dest="subparser" 指定的字段。
    # 例如用户输入 vllm serve ...，通常得到 "serve"。
    #
    # 判断这个子命令名称是否存在于 cmds 字典中。
    if args.subparser in cmds:

        # 通过命令名称取出对应的命令对象。
        cmd = cmds[args.subparser]

        # 根据解析后的命令行参数配置日志系统。
        configure_logging_from_args(args)

        # 调用命令对象的 validate() 方法校验参数。
        # 具体校验规则由每个命令对象实现。
        # 例如必填参数、参数组合和参数取值是否合法等。
        cmd.validate(args)

    # ============================================================
    # 第十部分：分发并执行命令
    # ============================================================

    # hasattr(obj, "属性名") 是 Python 内置函数：
    # 用于判断对象是否拥有某个属性。
    #
    # 前面注册子命令时，通过 set_defaults() 设置了：
    #   dispatch_function = cmd.cmd
    #
    # 当用户选择了一个已注册的子命令，
    # 解析得到的 args 通常就会带有 dispatch_function 属性。
    if hasattr(args, "dispatch_function"):

        # 真正调用用户所选命令的处理函数。
        #
        # args.dispatch_function 就是前面绑定的 cmd.cmd。
        # (args) 表示把解析完成的参数对象传给这个处理函数。
        #
        # 例如用户输入 vllm serve ...，
        # 这里就会进入 serve 命令对应的 cmd() 实现。
        #
        # 注意：到这里才开始执行具体子命令的处理逻辑。
        # main() 本身主要负责 CLI 初始化、参数解析和命令分发。
        args.dispatch_function(args)

    else:
        # 如果没有找到可执行的命令处理函数，
        # 就打印 CLI 帮助信息，告诉用户有哪些命令和参数可用。
        parser.print_help()


# ================================================================
# Python 模块入口保护
# ================================================================

# __name__ 是 Python 自动提供的模块级变量。
#
# 如果这个文件被直接作为脚本运行：
#   python -m vllm.entrypoints.cli.main
# 那么 __name__ 通常等于 "__main__"。
#
# 如果这个文件是被其他 Python 文件 import：
#   import vllm.entrypoints.cli.main
# 那么 __name__ 通常是 "vllm.entrypoints.cli.main"。
#
# 这个 if 的作用是：
# 只有当前文件被直接运行时，才自动调用 main()；
# 被其他模块导入时，不会仅仅因为 import 就自动启动 CLI。
if __name__ == "__main__":
    main()
