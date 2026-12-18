"""OpenAI 兼容的聊天接口客户端（只用标准库）。

地址和密钥从环境变量读取，代码里不出现密钥：
    LLM_BASE_URL  或 OPENAI_BASE_URL   例如 https://api.deepseek.com
    LLM_API_KEY   或 OPENAI_API_KEY

每次调用的 token 用量会累加在 client.usage 里，用来实测费用。
"""

from __future__ import annotations

import http.client
import itertools
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

# 连接层面的故障，值得重试。RemoteDisconnected、IncompleteRead 是 HTTPException，读响应体时的连接重置是 OSError，
# 它们都不会被包成 URLError
TRANSIENT_ERRORS = (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError)


class LLMError(RuntimeError):
    """模型接口出错（基础设施故障）。它的两个子类 ContextOverflow、ControlTokenInContext 是例外：
    那两种是模型自己这一局的失败，带 model_failure 属性，做题循环靠这个属性分类，不靠报错文字。"""


def _backoff(attempt: int, retry_after: Optional[str] = None, stop: Optional[threading.Event] = None) -> None:
    """重试前的等待：指数增长，带随机量（多个线程不会同时重试）。接口给了 Retry-After（被限流时）就按它来。
    给了停止信号时，等待期间信号一来就立刻结束等待，并且不再发下一次请求（抛 Interrupted）。"""
    delay = min(30, 2 ** attempt) * (0.5 + random.random())
    try:
        if retry_after:
            delay = max(delay, min(120.0, float(retry_after)))
    except ValueError:
        pass
    if stop is None:
        time.sleep(delay)
    elif stop.wait(delay):
        _check_stop(stop)


def _check_stop(stop: Optional[threading.Event]) -> None:
    if stop is not None and stop.is_set():
        from .pipeline import Interrupted
        raise Interrupted()


def _error_body(e: urllib.error.HTTPError, limit: int = 400) -> str:
    """读 HTTP 错误的正文，最多 limit 字节。正文读到一半连接断了也没关系：状态码已经拿到了，按状态码分类就行。
    早先直接 e.read()，正文被截断时这里会抛 IncompleteRead，而且是在 except 分支里抛的，整个重试循环就被跳过了。"""
    try:
        return e.read(limit).decode("utf-8", "replace")
    except Exception as read_error:  # noqa: BLE001
        return f"<error body unreadable: {read_error!r}>"


# 服务端明确说"输入放不进上下文"的几种说法（OpenAI 兼容接口的错误码，以及 vLLM 的报错原文）。
# 只认这些：早先凡是 400 而且正文里有 "too long" 就算，"request ID is too long" 之类不相干的 400 也会被归成模型失败
# string_above_max_length 是通用的"某个字符串字段太长"：只有超长的是输入本身（param 指向 prompt / messages / input）时才算，
# 别的字段（例如 request_id、user）太长是调用方的参数问题，不是模型把上下文写满了
_OVERFLOW_CODES = ("context_length_exceeded",)
_LENGTH_CODES = ("string_above_max_length",)
_INPUT_PARAMS = ("prompt", "messages", "input")
_OVERFLOW_PHRASES = ("maximum context length", "maximum model length", "context length exceeded", "context_length_exceeded",
                     "longer than the maximum model length", "exceeds the model's context", "max_model_len")


def _is_context_overflow(status: int, detail: str) -> bool:
    if status != 400:
        return False
    try:
        err = json.loads(detail)
        err = err.get("error", err) if isinstance(err, dict) else {}
        code = str(err.get("code") or "") if isinstance(err, dict) else ""
        if code in _OVERFLOW_CODES:
            return True
        if code in _LENGTH_CODES:
            param = str(err.get("param") or "")
            return param.replace("[", ".").split(".")[0] in _INPUT_PARAMS
    except ValueError:
        pass
    low = detail.lower()
    return any(p in low for p in _OVERFLOW_PHRASES)


class ChatClient:
    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 temperature: float = 0.7, top_p: float = 0.9, max_tokens: int = 1024,
                 timeout: float = 120.0, retries: int = 4, extra_body: Optional[dict] = None):
        self.model = model
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        self._api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        if not self.base_url:
            raise LLMError("请设置环境变量 LLM_BASE_URL（或 OPENAI_BASE_URL）")
        if not self._api_key:
            raise LLMError("请设置环境变量 LLM_API_KEY（或 OPENAI_API_KEY）")
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.extra_body = extra_body or {}
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self._lock = threading.Lock()
        self.stop: Optional[threading.Event] = None      # 批处理脚本在这里挂上停止信号：置位后不再发新请求

    def __call__(self, messages: list[dict], **overrides) -> str:
        """纯文本对话：返回模型输出的文本（带推理内容的模型会把推理拼成 <think> 块）。"""
        msg = self.complete(messages, **overrides)
        text = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        if reasoning and "</think>" not in text:
            text = f"<think>\n{reasoning.strip()}\n</think>\n\n{text.lstrip()}"
        return text

    def complete(self, messages: list[dict], tools: Optional[list] = None, **overrides) -> dict:
        """返回接口给出的完整 message 字典（content / reasoning_content / tool_calls）。

        给了 tools 就走接口的原生工具调用，模型用它自己习惯的方式调用工具。
        """
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "top_p": self.top_p, "max_tokens": self.max_tokens, **self.extra_body, **overrides}
        if tools:
            body["tools"] = tools
        url = self.base_url + ("" if self.base_url.endswith("/chat/completions") else "/chat/completions")
        data = json.dumps(body).encode("utf-8")
        last = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=data, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"})
            retry_after = None
            _check_stop(self.stop)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read())
                msg = payload["choices"][0]["message"]
                if not isinstance(msg, dict):
                    raise KeyError("message is not an object")
                self._add_usage(payload.get("usage") or {})
                if payload.get("model"):      # 接口实际用的模型版本（别名背后是哪个模型），留作记录
                    self.usage["served_model"] = payload["model"]
                if msg.get("content") or msg.get("reasoning_content") or msg.get("tool_calls"):
                    return msg
                last = "empty completion"
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {_error_body(e, 300)!r}"
                if e.code in (400, 401, 403, 404):   # 请求本身有问题，重试没用
                    break
                retry_after = e.headers.get("Retry-After") if e.headers else None
            except (*TRANSIENT_ERRORS, KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError, UnicodeDecodeError) as e:
                last = repr(e)               # 连接故障，或者回来的不是预期的结构
            if attempt < self.retries:
                _backoff(attempt, retry_after, self.stop)
        raise LLMError(f"chat completion failed: {last}")

    def _add_usage(self, usage: dict) -> None:
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
            self.usage["completion_tokens"] += usage.get("completion_tokens", 0) or 0
            details = usage.get("prompt_tokens_details") or {}
            self.usage["cached_tokens"] += (usage.get("prompt_cache_hit_tokens") or details.get("cached_tokens") or 0)


def served_models(base_url: str, api_key: str = "EMPTY", timeout: float = 10.0) -> Optional[list]:
    """推理服务自己报告的模型列表（GET /models）。服务连不上或回答不合规时返回 None。
    vLLM 的每一项里有 id（对外的模型名）和 root（启动时给的权重路径）。"""
    url = base_url.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read()).get("data")
        return [m for m in data if isinstance(m, dict)] if isinstance(data, list) else None
    except (*TRANSIENT_ERRORS, ValueError, AttributeError):
        return None


TOOL_CALL_END = "</tool_call>"
# 每个请求都明确带上的参数（vLLM 的扩展字段）。不带的话，vLLM 会替我们填默认值，而那些默认值不是我们要的：
#   - 采样参数：vLLM 默认读模型目录里的 generation_config.json 当作"请求没写时的默认值"。Qwen3 的那个文件里有
#     top_k=20。温度为 0 时不受影响；温度大于 0（测稳定性、筛 RL 题）时会悄悄按 top-k 20 采样，
#     而 RL 训练时框架直接构造采样参数、不做 top-k。筛题时的难度分布就和训练时不是同一个了。
#     所以 top_k、repetition_penalty 都明确写出来（top_k 由 CompletionClient 的参数给，默认 0 = 不截断）。
#   - skip_special_tokens 默认是 True：vLLM 先把特殊标记从文本里去掉，再匹配停止词。<|im_start|> 是特殊标记但不是
#     结束标记，被去掉之后停止词永远匹配不上；模型漏写 <|im_end|>、接着自己写出下一个角色的开头时就停不下来，
#     伪造的那一轮会被当成这一轮的输出。设成 False 后，这些标记原样出现在文本里，停止词和下面的截断都能看到。
#   - add_special_tokens：提示词是我们自己拼好的完整文本，不要再自动加任何标记。
# （这几条是第九轮审核里 Gemini 对照 vLLM 0.11.0 源码指出的。）
SAMPLING_DEFAULTS = {"repetition_penalty": 1.0, "skip_special_tokens": False, "spaces_between_special_tokens": False,
                     "add_special_tokens": False}
_CONTROL_MARKERS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")


class CompletionClient:
    """小模型推理：把整局对话拼成一段文本，交给"文本续写"接口（/v1/completions）写出下一轮。

    不走聊天接口（/v1/chat/completions）的原因：聊天接口由服务端用模板重新拼文本，模型上一轮写的内容
    会被解析后重新排版（例如 <think> 前后的换行）。这里自己拼，模型看到的历史和它当初写出来的逐字相同，
    也和 SFT 训练时的文本逐字相同（用的是同一个 sft_data.render_chatml）。

    服务端可以是 vLLM 或任何 OpenAI 兼容的推理服务。地址从参数或环境变量 STUDENT_BASE_URL 读取，
    和老师模型的 LLM_BASE_URL 分开，这样接管式纠错可以同时用两个模型。本地推理服务不需要密钥。

    调用方式与老师相同：client(messages) → 这一轮的文本。模型什么都没写出来时返回空字符串
    （由做题循环记为一次无效调用），只有接口本身出错才抛 LLMError。
    """

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 temperature: float = 0.0, top_p: float = 1.0, max_tokens: int = 768,
                 timeout: float = 300.0, retries: int = 2, extra_body: Optional[dict] = None,
                 include_stop_str: bool = True, top_k: int = 0):
        self.model = model
        self.top_k = top_k                   # 0 = 不做 top-k 截断（vLLM 的写法）
        self.include_stop_str = include_stop_str
        # 地址可以给多个，用逗号分开（每张显卡起一个推理服务、加载同一份权重）：请求在它们之间轮流发，
        # 某一个失败时重试会换下一个
        self.base_urls = [u.strip().rstrip("/") for u in (base_url or os.environ.get("STUDENT_BASE_URL") or "").split(",") if u.strip()]
        if not self.base_urls:
            raise LLMError("请给出小模型推理服务的地址（--student-url 或环境变量 STUDENT_BASE_URL），例如 http://127.0.0.1:8000/v1")
        self.base_url = self.base_urls[0]
        self._turn = itertools.count()
        self._api_key = api_key or os.environ.get("STUDENT_API_KEY") or "EMPTY"
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.extra_body = extra_body or {}
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "truncated": 0, "empty": 0}
        self._lock = threading.Lock()
        self.stop: Optional[threading.Event] = None      # 批处理脚本在这里挂上停止信号：置位后不再发新请求

    def prompt(self, messages: list[dict]) -> str:
        from .sft_data import IM_START, render_chatml        # 放在函数里：sft_data 不依赖本模块，避免循环导入
        return render_chatml(messages)[0] + f"{IM_START}assistant\n"

    def __call__(self, messages: list[dict], **overrides) -> str:
        from .sft_data import SampleError
        try:
            prompt = self.prompt(messages)
        except SampleError as e:
            # 对话里（模型之前写的内容或工具返回里）出现了对话控制符，拼不出合法的输入。这是这一局的结果，重试也一样
            raise ControlTokenInContext(str(e))
        body = {"model": self.model, "prompt": prompt, "temperature": self.temperature,
                "top_p": self.top_p, "max_tokens": self.max_tokens, "stop": [TOOL_CALL_END, *_CONTROL_MARKERS],
                **SAMPLING_DEFAULTS, "top_k": self.top_k, **self.extra_body, **overrides}
        if self.include_stop_str:
            # vLLM 的扩展参数：把停止词原样留在返回的文本里。这样"是不是写到了 </tool_call>"直接看文本就知道，不用猜
            body.setdefault("include_stop_str_in_output", True)
        first = next(self._turn)
        data = json.dumps(body).encode("utf-8")
        last = None
        for attempt in range(self.retries + 1):
            base = self.base_urls[(first + attempt) % len(self.base_urls)]
            url = base + ("" if base.endswith("/completions") else "/completions")
            req = urllib.request.Request(url, data=data, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"})
            retry_after = None
            _check_stop(self.stop)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read())
                choice = payload["choices"][0]
                text = choice["text"]
                if not isinstance(text, str):
                    # 没有 text 字段、或者它不是字符串：服务端（或中间的代理）回了一个不合规的 200。
                    # 不能当成"模型什么都没写"：那样接口故障会被记成模型的无效输出
                    raise KeyError("choices[0].text is not a string")
                # 写到 </tool_call> 就停，和 RL 训练时框架的做法一致（那里一轮也是到 </tool_call> 为止，
                # 后面的 <|im_end|> 由环境补上）。
                for marker in _CONTROL_MARKERS:          # 控制符之后的内容不要（包括控制符本身）
                    text = text.split(marker)[0]
                if TOOL_CALL_END in text:
                    text = text.split(TOOL_CALL_END)[0] + TOOL_CALL_END
                elif choice.get("stop_reason") == TOOL_CALL_END and text.count("<tool_call>") > text.count(TOOL_CALL_END):
                    # 服务端没有把停止词留在文本里，但明确说了是被 </tool_call> 截断的：补回去。
                    # 服务端什么都没说的时候不补：那样会把"模型自己没合上工具调用"的格式错误悄悄修成合法调用
                    text += TOOL_CALL_END
                usage = payload.get("usage") or {}
                with self._lock:
                    self.usage["calls"] += 1
                    self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
                    self.usage["completion_tokens"] += usage.get("completion_tokens", 0) or 0
                    self.usage["truncated"] += choice.get("finish_reason") == "length"
                    self.usage["empty"] += not text.strip()
                return text
            except urllib.error.HTTPError as e:
                detail = _error_body(e)
                if _is_context_overflow(e.code, detail):
                    # 对话已经长到放不进模型的上下文：这是这一局的结果，不是接口故障，重试没有用
                    raise ContextOverflow(detail[:200])
                last = f"HTTP {e.code}: {detail!r}"
                if e.code in (400, 401, 403, 404):
                    break
                retry_after = e.headers.get("Retry-After") if e.headers else None
            except (*TRANSIENT_ERRORS, KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError, UnicodeDecodeError) as e:
                last = repr(e)               # 连接故障，或者回来的不是预期的结构
            if attempt < self.retries:
                _backoff(attempt, retry_after, self.stop)
        raise LLMError(f"completion failed: {last}")


class ContextOverflow(LLMError):
    """对话超过了模型的上下文上限。算作模型这一局做失败了，不算接口故障。"""
    model_failure = "context_overflow"


class ControlTokenInContext(LLMError):
    """对话里出现了对话控制符，拼不出合法的输入。算作这一局做失败了，不算接口故障。"""
    model_failure = "control_token"
