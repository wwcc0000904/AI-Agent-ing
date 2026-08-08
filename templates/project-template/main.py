"""项目入口"""
import config


def main():
    """主函数"""
    print(f"Default model: {config.DEFAULT_MODEL}")
    print(f"Max tokens: {config.MAX_TOKENS}")
    print(f"Temperature: {config.TEMPERATURE}")
    print("Hello, AI Agent Engineer!")


if __name__ == "__main__":
    main()
