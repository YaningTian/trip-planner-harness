"""LLM服务模块"""

from ..agent_runtime import LLMClient
from ..config import get_settings

# 全局LLM实例
_llm_instance = None


def get_llm() -> LLMClient:
    """
    获取LLM实例(单例模式)
    
    Returns:
        LLM 客户端实例
    """
    global _llm_instance
    
    if _llm_instance is None:
        settings = get_settings()
        
        _llm_instance = LLMClient()
        
        print(f"✅ LLM服务初始化成功")
        print(f"   提供商: {_llm_instance.provider}")
        print(f"   模型: {_llm_instance.model}")
    
    return _llm_instance


def reset_llm():
    """重置LLM实例(用于测试或重新配置)"""
    global _llm_instance
    if _llm_instance is not None:
        _llm_instance.close()
    _llm_instance = None


def close_llm() -> None:
    reset_llm()

