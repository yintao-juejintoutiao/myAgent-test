"""本地内存版 Redis 替代品：无需 Redis 服务端或 Docker。

仅实现本项目需要的字符串缓存与互斥锁能力：
- dict 存储数据；
- threading.RLock 保证多线程访问安全；
- get 时检查 TTL，过期即删除并返回 None；
- setnx 用于抢锁，键存在（且未过期）时返回 False。
"""

from __future__ import annotations

import threading
import time
from typing import Any


class MockRedis:
    """线程安全的进程内 KV 缓存，接口对齐常用 Redis 命令。"""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}  # 实际数据
        self._expires: dict[str, float] = {}  # key -> 过期时间戳（time.time）
        self._lock = threading.RLock()  # 可重入锁，允许类内部方法互相调用

    def _drop_if_expired(self, key: str) -> None:
        """如果 key 已过期，立即清理；调用方必须已持有 self._lock。"""
        expire_at = self._expires.get(key)  # 读取过期时间
        if expire_at is not None and expire_at <= time.time():  # 已过期
            self._data.pop(key, None)  # 删除数据
            self._expires.pop(key, None)  # 删除过期时间
        # 清理结束

    def get(self, key: str) -> Any | None:
        """读取 key；TTL 到期时自动删除并返回 None。"""
        with self._lock:  # 加锁
            self._drop_if_expired(key)  # 先处理过期
            return self._data.get(key)  # 返回值或 None

    def set(self, key: str, value: Any, ex: int | float | None = None) -> None:
        """写入 key；ex 为秒级过期时间，None 表示永不过期。"""
        with self._lock:  # 加锁
            self._data[key] = value  # 写入数据
            if ex is None:  # 未指定过期时间
                self._expires.pop(key, None)  # 清理旧 TTL，变为永不过期
            else:  # 指定了过期时间
                self._expires[key] = time.time() + float(ex)  # 计算过期时间戳
        # 写入结束

    def setnx(self, key: str, value: Any) -> bool:
        """仅当 key 不存在（或已过期）时写入；抢到返回 True。"""
        with self._lock:  # 加锁
            self._drop_if_expired(key)  # 过期键视为不存在
            if key in self._data:  # 已有有效值
                return False  # 抢锁失败
            self._data[key] = value  # 写入值
            self._expires.pop(key, None)  # setnx 不继承 TTL
            return True  # 抢锁成功

    def delete(self, key: str) -> int:
        """删除 key；返回 1 表示确实删掉了，0 表示本来就不存在。"""
        with self._lock:  # 加锁
            existed = key in self._data  # 先判断是否存在（不能用值是否为 None 判断）
            self._data.pop(key, None)  # 删除数据
            self._expires.pop(key, None)  # 删除过期时间
            return 1 if existed else 0  # 返回结果

    def compare_and_delete(self, key: str, value: Any) -> bool:
        """仅当 key 当前值等于 value 时删除，用于安全释放互斥锁。"""
        with self._lock:  # 加锁
            self._drop_if_expired(key)  # 先处理过期
            if key not in self._data or self._data[key] != value:  # 值不匹配（锁已被别人持有）
                return False  # 不能误删别人的锁
            self._data.pop(key, None)  # 删除锁
            self._expires.pop(key, None)  # 删除 TTL
            return True  # 释放成功
