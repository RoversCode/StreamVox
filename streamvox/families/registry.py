"""集中维护注册模型名称到模型家族实现的映射表。"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..hardware import ModelFootprintProfile
from .base import BaseModelFamily


@dataclass
class FamilyRegistry:
    """管理所有已接入的模型家族声明实例（取代旧 ``ModelRegistry``）。"""

    _families: dict[str, BaseModelFamily] = field(default_factory=dict)

    def register(self, family: BaseModelFamily) -> None:
        """按 ``model_name`` 登记模型家族；同名重复登记会覆盖旧实例。

        Args:
            family: 实现 ``BaseModelFamily`` 协议的家族实例。
        """
        name = getattr(family, "model_name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("family.model_name 必须为非空字符串。")
        self._families[name] = family

    def unregister(self, model_name: str) -> bool:
        """移除指定名称的模型家族登记。

        Args:
            model_name: 待移除的模型名称。

        Returns:
            存在并成功移除时返回 ``True``，否则返回 ``False``。
        """
        return self._families.pop(model_name, None) is not None

    def get(self, model_name: str) -> BaseModelFamily:
        """按模型名称查询已注册的模型家族。

        Args:
            model_name: 注册模型名称。

        Returns:
            对应的 ``BaseModelFamily`` 实例。

        Raises:
            KeyError: 模型未注册时抛出。
        """
        try:
            return self._families[model_name]
        except KeyError as exc:
            raise KeyError(f"unsupported model: {model_name}") from exc

    def __contains__(self, model_name: object) -> bool:
        """支持 ``model_name in registry`` 成员判断。"""
        return isinstance(model_name, str) and model_name in self._families

    def list_models(self) -> list[str]:
        """按字典序返回全部已注册的模型名称列表。"""
        return sorted(self._families)

    def get_hardware_profile(self, model_name: str) -> ModelFootprintProfile | None:
        """查询指定模型声明的硬件资源建议档位。

        Args:
            model_name: 注册模型名称。

        Returns:
            ``ModelFootprintProfile`` 实例，未提供硬件建议时返回 ``None``。
        """
        family = self.get(model_name)
        getter = getattr(family, "get_hardware_profile", None)
        if getter is None:
            return None
        return getter()


default_registry = FamilyRegistry()
