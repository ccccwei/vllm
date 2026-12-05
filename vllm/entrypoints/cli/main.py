# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CLI entrypoints of vLLM.

Note that all future modules must be lazily loaded within main
to avoid certain eager import breakage.
"""

import importlib.metadata
# Python 标准库：读取已安装 Python 包的元数据。
# 这里用于获取 vLLM 的版本号，供 --version 参数显示。

import sys
# Python 标准库：提供与 Python 解释器和运行环境交互的能力。
# 这里主要使用：
# - sys.argv：读取用户在终端输入的命令行参数；
# - sys.exit()：在发生错误时退出当前进程。

from importlib.util import find_spec
# find_spec() 用于检查 Python 是否能够找到指定模块。
# 这里先检查 vllm_omni 是否存在，再决定是否导入它。

from vllm.logger import configure_logging_from_args, init_logger
# 导入 vLLM 的日志工具：
# - init_logger()：初始化当前模块使用的 logger；
# - configure_logging_from_args()：根据命令行参数配置日志。

logger = init_logger(__name__)
# 创建当前模块的日志对象。
# __name__ 是 Python 内置变量：
# - 直接运行模块时通常为 "__main__"；
# - 被其他模块导入时通常为模块的完整名称。


def maybe_run_omni() -> bool:
    """检查是否需要把 CLI 入口交给 vLLM Omni。

    返回 True：Omni 已经接管入口，普通 vLLM CLI 不再继续初始化。
    返回 False：没有使用 --omni，普通 vLLM CLI 继续执行。

    -> bool 是返回值类型标注，表示函数预期返回布尔值。
    """

    # sys.argv 保存当前进程的命令行参数。
    # 例如执行：
    #   vllm serve Qwen/Qwen3-8B
    # sys.argv 中会包含启动脚本路径、serve 和模型名称等参数。
    #
    # 如果没有传入 --omni，就不走 Omni 分支，直接返回 False。
    if "--omni" not in sys.argv:
        return False

    # 先检查 Python 是否能找到 vllm_omni 模块。
    # find_spec() 找到模块时会返回模块的导入规格对象；
    # 找不到时返回 None。
    #
    # 这里先检查而不是直接 import，是为了在模块缺失时给出明确错误，
    # 也避免因为 Omni 版本或模块路径变化而直接触发导入错误。
    spec = find_spec("vllm_omni")

    # 如果 spec 为 None，说明当前 Python 环境找不到 vllm_omni。
    if spec is None:
        # 输出错误日志，提示用户 --omni 需要安装 vllm-omni。
        logger.error(
            "--omni flag requires a valid instance of vllm-omni to be installed."
        )

        # sys.exit(1) 结束当前进程，并返回非零退出码。
        # 通常退出码 0 表示正常结束，非零表示发生错误。
        sys.exit(1)

    # 只有确认模块存在后，才从 vLLM Omni 项目导入它自己的 main()。
    # as omni_main 是给导入的 main 函数起别名，
    # 避免和当前文件中的 main() 名称冲突。
    from vllm_omni.entrypoints.cli.main import main as omni_main

    # 记录日志：当前 CLI 入口将委托给 vLLM Omni。
    logger.info("Delegating entrypoint handling to vllm-omni")

    # 调用 Omni 自己的入口函数。
    # 从这里开始，具体命令处理交给 vLLM Omni。
    omni_main()

    # Omni 入口返回后，告诉外层 main()：Omni 分支已经处理过。
    return True


def main():
    """vLLM 命令行程序的主入口。

    这里主要负责 CLI 的初始化、命令注册、参数解析和命令分发；
    它本身并不直接执行模型的 GPU 推理。
    """

    # ============================================================
    # 第一部分：检查是否需要交给 vLLM Omni
    # ============================================================

    # 调用 maybe_run_omni()。
    # 如果返回 True，说明 Omni 已经接管入口，直接结束当前 main()。
    # 如果返回 False，则跳过 return，继续执行普通 vLLM CLI 流程。
    if maybe_run_omni():
        return

    # ============================================================
    # 第二部分：延迟导入 CLI 命令模块
    # ============================================================

    # 这些 import 特意放在 main() 函数内部，这种方式叫 Lazy Import
    #（延迟导入）。
    #
    # Python 首次导入模块时，通常会加载模块并执行模块顶层代码。
    # 如果在文件最顶部导入，可能会在 CLI 真正需要这些模块之前，
    # 就提前触发它们的初始化逻辑或依赖导入。
    #
    # vLLM 文件顶部的说明明确要求 CLI 模块在 main() 中延迟加载，
    # 以避免某些 eager import（提前导入）造成的问题。
    #
    # 注意：下面的 import 是导入模块对象，不是立即执行其中的命令函数。

    import vllm.entrypoints.cli.benchmark.main
    # benchmark 命令模块，提供性能测试相关 CLI 命令。

    import vllm.entrypoints.cli.collect_env
    # collect-env 命令，用于收集和展示运行环境信息。

    import vllm.entrypoints.cli.download_kernels
    # download-kernels 命令，用于下载预编译的 GPU Kernel。

    import vllm.entrypoints.cli.launch
    # launch 相关 CLI 命令。

    import vllm.entrypoints.cli.openai
    # OpenAI 兼容 API 相关 CLI 命令。

    import vllm.entrypoints.cli.preload
    # preload 相关 CLI 命令。

    import vllm.entrypoints.cli.run_batch
    # run-batch 相关 CLI 命令，用于批量运行请求。

    import vllm.entrypoints.cli.serve
    # serve 命令：启动模型推理服务。
    # 这是我们后续重点追踪的命令分支。

    import vllm.entrypoints.cli.snapshot
    # snapshot 相关 CLI 命令。

    # 从公共启动模块 startup 中导入两个对象：
    # - VLLM_SUBCMD_PARSER_EPILOG：命令行帮助信息末尾使用的说明文本模板；
    # - cli_env_setup：CLI 启动阶段执行的环境初始化函数。
    # 具体初始化了什么，需要继续进入 startup.py 查看实现。
    from vllm.entrypoints.common.startup import VLLM_SUBCMD_PARSER_EPILOG, cli_env_setup

    # 导入 vLLM 自己封装的命令行参数解析器类。
    # 它基于 Python 标准库 argparse 扩展，负责解析用户输入的命令和参数。
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # ============================================================
    # 第三部分：整理所有 CLI 命令模块
    # ============================================================

    # CMD_MODULES 是一个列表，保存上面导入的 Python 模块对象。
    # 可以先把它理解为“待注册命令模块清单”。
    #
    # 后面的 for 循环会逐个访问这些模块的 cmd_init() 方法，
    # 让每个模块初始化自己的命令对象，再将命令注册到参数解析器。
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

    # sys.argv[1:2] 是 Python 的切片操作：
    # - sys.argv[0] 通常是启动脚本自身；
    # - sys.argv[1] 是用户输入的第一个参数，通常是子命令；
    # - [1:2] 取下标 1 到下标 2 之前的元素，结果仍然是一个列表。
    #
    # 例如：
    #   vllm serve Qwen/Qwen3-8B
    # sys.argv[1:2] 的结果是 ["serve"]。
    #
    # 如果第一个子命令不是 snapshot，就执行 CLI 环境初始化。
    # snapshot 被特殊排除；具体原因需要结合 snapshot 和 startup 的实现分析，
    # 不能仅凭这一行代码推断。
    if sys.argv[1:2] != ["snapshot"]:
        cli_env_setup()

    # 调用 benchmark 模块中的 maybe_exec_rust_bench()。
    # 是否需要执行 Rust 版本的 benchmark，以及具体如何执行，
    # 都封装在这个函数内部；这里负责调用它。
    vllm.entrypoints.cli.benchmark.main.maybe_exec_rust_bench()

    # ============================================================
    # 第五部分：处理 bench 命令的平台默认值
    # ============================================================

    # 判断用户是否执行 bench 子命令。
    # len(sys.argv) > 1 用来确保存在第一个用户参数，
    # 然后检查 sys.argv[1] 是否等于 "bench"。
    if len(sys.argv) > 1 and sys.argv[1] == "bench":

        # 输出 DEBUG 级别日志，说明检测到了 bench 命令。
        # 日志说明这里需要确保平台不是 UnspecifiedPlatform，
        # 以避免设备类型推断错误。
        logger.debug(
            "Bench command detected, must ensure current platform is not "
            "UnspecifiedPlatform to avoid device type inference error"
        )

        # 在 bench 分支中导入平台管理模块。
        from vllm import platforms

        # 检查 vLLM 当前平台是否仍然处于未指定状态。
        if platforms.current_platform.is_unspecified():

            # 如果平台尚未确定，则导入 CPU 平台实现类。
            from vllm.platforms.cpu import CpuPlatform

            # 将当前平台设置为 CPU 平台。
            # 注意：这不是无条件把所有 vLLM 推理切换到 CPU；
            # 它只发生在 bench 命令且当前平台未指定的条件下。
            platforms.current_platform = CpuPlatform()

            # 记录平台切换日志。
            logger.info(
                "Unspecified platform detected, switching to CPU Platform instead."
            )

    # ============================================================
    # 第六部分：创建命令行参数解析器
    # ============================================================

    # 创建 FlexibleArgumentParser 对象。
    # parser 是后续注册参数、解析用户输入的核心对象。
    parser = FlexibleArgumentParser(
        # description：用户查看帮助信息时显示的程序描述。
        description="vLLM CLI",

        # epilog：帮助信息末尾显示的补充说明。
        # VLLM_SUBCMD_PARSER_EPILOG 是字符串模板；
        # .format(subcmd="[subcommand]") 会替换模板中的占位内容。
        epilog=VLLM_SUBCMD_PARSER_EPILOG.format(subcmd="[subcommand]"),
    )

    # 给 parser 添加 -v 和 --version 两个版本选项。
    parser.add_argument(
        "-v",
        "--version",

        # action="version" 表示 argparse 遇到该选项时，
        # 自动打印下面指定的版本字符串并结束参数解析。
        action="version",

        # 从当前 Python 环境中已安装的 vLLM 包元数据读取版本号。
        version=importlib.metadata.version("vllm"),
    )

    # 创建子命令解析器。
    # vLLM 有多个子命令，例如：
    #   vllm serve ...
    #   vllm bench ...
    #   vllm collect-env ...
    #
    # add_subparsers() 用于管理这些子命令各自的参数定义。
    # required=False：允许用户不提供子命令。
    # dest="subparser"：解析完成后，把子命令名称保存到 args.subparser。
    subparsers = parser.add_subparsers(required=False, dest="subparser")

    # 创建空字典，用来保存“命令名称 -> 命令对象”的映射。
    # 例如后面可能出现 cmds["serve"] = serve 命令对象。
    # 解析出用户选择的命令后，就可以通过名称找到对应对象。
    cmds = {}

    # ============================================================
    # 第七部分：逐个初始化命令，并注册到参数解析器
    # ============================================================

    # 遍历 CMD_MODULES 列表。
    # 每次循环，cmd_module 就代表其中一个模块对象。
    for cmd_module in CMD_MODULES:

        # snapshot 模块有特殊的初始化逻辑。
        # is 是 Python 的对象身份比较，判断两个变量是否指向同一个对象。
        if cmd_module is vllm.entrypoints.cli.snapshot:

            # 判断用户输入的前两个参数是否恰好是：
            #   ["snapshot", "create"]
            #
            # sys.argv[1:3] 是切片，取出第 1、2 个用户参数。
            # 比较结果是 True 或 False。
            #
            # 将结果传给 snapshot.cmd_init() 的 create_requested 参数，
            # 让 snapshot 模块根据是否请求 create 来决定如何初始化命令。
            new_cmds = cmd_module.cmd_init(
                create_requested=sys.argv[1:3] == ["snapshot", "create"]
            )
        else:
            # 其他命令模块统一调用 cmd_init() 进行初始化。
            # 返回值 new_cmds 是当前模块创建的命令对象集合。
            # cmd_init() 的具体实现需要进入对应模块查看。
            new_cmds = cmd_module.cmd_init()

        # 一个模块可能提供一个或多个命令对象，因此继续遍历。
        for cmd in new_cmds:

            # 调用命令对象的 subparser_init()：
            # 将该命令及其参数定义注册到总的子命令解析器 subparsers。
            #
            # set_defaults(dispatch_function=cmd.cmd)：
            # 给这个子命令解析器设置一个默认属性 dispatch_function，
            # 属性值是当前命令对象的 cmd 方法。
            #
            # 用户选择这个子命令并完成参数解析后，
            # argparse 会把该默认属性放到最终的 args 对象中。
            # 后面就可以通过 args.dispatch_function 找到真正的处理函数。
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)

            # 将命令对象保存到 cmds 字典：
            # key   = cmd.name（命令名称，例如 "serve"）
            # value = cmd（对应的命令对象）
            # 后面会通过 args.subparser 查找这个字典。
            cmds[cmd.name] = cmd

    # ============================================================
    # 第八部分：解析用户在终端输入的参数
    # ============================================================

    # 正式解析用户输入的命令行参数。
    # 不显式传入参数时，argparse 默认读取 sys.argv。
    #
    # 例如用户输入：
    #   vllm serve Qwen/Qwen3-8B --port 8000
    #
    # parse_args() 会按照前面注册的参数规则解析输入，
    # 并返回一个 Namespace 对象，这里命名为 args。
    # args 中会保存子命令、模型名称、端口等解析结果，
    # 也会包含前面通过 set_defaults() 绑定的 dispatch_function。
    args = parser.parse_args()

    # ============================================================
    # 第九部分：找到命令对象、配置日志并校验参数
    # ============================================================

    # args.subparser 是前面通过 dest="subparser" 指定的字段。
    # 例如用户输入 vllm serve ...，解析后通常得到 "serve"。
    # 判断这个子命令名称是否存在于 cmds 字典中。
    if args.subparser in cmds:

        # 根据命令名称取出对应的命令对象。
        cmd = cmds[args.subparser]

        # 根据解析后的命令行参数配置日志系统。
        configure_logging_from_args(args)

        # 调用当前命令对象的 validate() 方法校验参数。
        # 具体校验规则由各命令对象实现，例如必填参数和参数取值等。
        cmd.validate(args)

    # ============================================================
    # 第十部分：分发并执行用户选择的命令
    # ============================================================

    # hasattr(obj, "属性名") 是 Python 内置函数，
    # 用于判断一个对象是否拥有指定属性。
    #
    # 前面注册子命令时，通过 set_defaults() 设置了：
    #   dispatch_function = cmd.cmd
    #
    # 用户选择已注册的子命令后，解析得到的 args 对象通常会带有
    # dispatch_function 属性。
    if hasattr(args, "dispatch_function"):

        # 真正调用用户选择的命令处理函数。
        # args.dispatch_function 就是前面绑定的 cmd.cmd。
        # (args) 表示把解析完成的参数对象传给这个处理函数。
        #
        # 例如用户输入 vllm serve ...，
        # 这里就会进入 serve 命令对应的 cmd() 实现。
        #
        # 到这里才开始执行具体子命令的处理逻辑；
        # main() 本身主要负责 CLI 初始化、参数解析和命令分发。
        args.dispatch_function(args)
    else:
        # 如果用户没有选择可执行的子命令，
        # 就打印 CLI 帮助信息，展示可用命令和参数。
        parser.print_help()


# ================================================================
# Python 模块入口保护
# ================================================================

# __name__ 是 Python 自动提供的模块级变量。
#
# 如果这个文件被直接作为脚本运行，例如：
#   python -m vllm.entrypoints.cli.main
# 那么 __name__ 通常等于 "__main__"。
#
# 如果这个文件被其他 Python 文件 import，
# 那么 __name__ 通常是模块的完整名称：
#   vllm.entrypoints.cli.main
#
# 因此，这个判断保证只有直接运行当前模块时才自动调用 main()；
# 被其他模块导入时，不会仅仅因为 import 就自动启动 CLI。
if __name__ == "__main__":
    main()
