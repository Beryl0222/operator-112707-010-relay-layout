# 张量交换缓冲及分块布局资料

资料是本地合成数据。交换记录见 `samples/request.json`。同名张量存为独立的 NumPy 文件，允许在有限工作区内按需内存映射读取。坐标、版本和操作用语见 [交换约定](exchange.md)。

使用 Python 3.11。安装固定版本依赖后，可以列出资料以及执行输入一致性检查。

```sh
python3 -m pip install -r requirements.txt
python3 inspect_materials.py
python3 -m unittest discover -s tests -v
```

资料清单会显示张量形状、类型和字节数。检查只读取合成资料，不会修改交换文件。
