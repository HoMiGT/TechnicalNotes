# Python Call Rust
> 1. 创建新的Rust项目    
> `cargo new --lib --edition 2021 example`     
> 2. 创建本地环境的虚拟环境    
> `uv venv .venv`
> 3. 使用虚拟环境安装必要库
> ```
> # 激活虚拟环境 激活更加方便
> ./.venv/Scripts/activate
> pip install maturin
> python t.py 
> 
> # 或者直接通过uv来进行
> uv pip install --python .venv maturin
> uv run python t.py
> ```
> 4. 配置对齐     
> 4.1 Cargo.toml
> ```toml
> [lib]
> name = "example"
> crate-type = ["cdylib"]
> 
> [dependencies]
> # 指定稳定的python api 
> pyo3 = {version="0.30.1", features=["abi3-py314"]}
> ```
> 4.2 pyproject.toml
> ```toml
> [build-system]
> requires = ["maturin>=1.0,<2.0"]
> build-backend = "maturin"
> [tool.maturin]
> module-name = "example"
> ```
> 4.3 src/lib.rs
> ```rust
> use pyo3::exceptions::{PyOverflowError, PyValueError};
> use pyo3::prelude::*; 
> use pyo3::types::{PyBytes, PyDict, PyTuple};
> use std::collections::HashMap;
> 
> /// 整数相加
> /// 参数：a,b Python int, 需在Rust i64的取值范围内
> /// 返回：Python int, 如超出范围，抛OverflowError
> /// Python: example.add(1,2)
> #[pyfunction]
> fn add(a:i64, b:i64) -> PyResulti64{
>     a.checked_add(b)
>       .ok_or_else(|| PyOverflowError::new_err("integer addition overflowed i64"))
> }
> 
> /// 生成问候    
> /// 参数
> ///     name: Python str ,只能按位置传入    
> ///     count: 非负整数，默认1，可按位置或关键字传入，表示重复次数    
> ///     greeting: Python str 或 None, 默认None，只能作为关键字传入    
> ///     suffix: Python str 或 None, 默认Nonne, 只能作为关键字传入，为None时使用 ! 结尾
> /// 返回 Python list[str]
> /// Python:
> ///     example.greet("Rust")  # ["Hello, Rust!"]
> ///     example.greet("Rust", 2, greeting="Hi", suffix=".")  # ["Hi, Rust.", "Hi, Rust."]
> #[pyfunction(signature=(name,/,count=1,*,greeting="Hello", suffix=None))]
> fn greet(name:&str, count: size, greeting:&str, suffix:Option<&str>) -> Vec<String>{
>     let message = format!("{greeting}, {name}{}", suffix.unwrap_or("!"));
>     vec![message; count]
> }
>
> /// 任意数量的位置参数和关键字参数
> /// 参数
> ///     args: Python 传入 *args, 类型为 tuple， 元素可以是任意 Python 对象
> ///     kargs: Python 传入 **kwargs, 类型为 dict, 未传入关键字时为None
> /// 返回 (args, kwargs) 元组，这些对象并未转换成 Rust 数据类型
> /// Python: example.summarize([1.0,2.5], {"items": 2})  # (3.5, {"item": 2})
> #[pyfunction(signature=(*args,**kwargs))]
> fn collect_arguments(args: &Bound<'_, PyTuple>, kwargs:Option<'_,PyDict>)->(Py<PyTuple>, Py<PyDict>){
>     (
>         args.clone().unbind(),
>         kwargs.map(|value| value.clone().unbind()),
>     )
> }
>
> /// Python 集合 与 Rust 集合转换
> /// 参数
> ///     values: Python 数字列表，转换为Vec<f64>
> ///     labels: Python dict[str, int], 转换为 HashMap<String, i64>
> /// 返回 (总和， labels) 元组， 分别对应 Python float 和 dict
> #[pyfunction]
> fn summarize(values: Vec<f64>, labels: HashMap<String, i64>) -> (f64, HashMap<String, i64>) {
>     (values.iter().sum(), labels)
> }
>
> /// 反转字节序列
> /// 参数
> ///     data: Python bytes, 对应 Rust 的字节切片 &[u8]
> ///     py: 由 PyO3 自动提供的Python解释器上下文，调用时不需要传入
> /// 返回 新的 Python bytes
> /// Python: example.reverse_bytes(b"hello")  # b"olleh"
> #[pyfunction]
> fn reverse_bytes<'py>(py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes>{
>     let reversed: Vec<u8> = data.iter().rev().copied().collect();
>     PyBytes::new(py, &reversed)
> }
>
> /// 可从 Python 中创建和使用计数器类
> /// Python:
> ///     counter = example.Counter(10, name="demo")
> ///     counter.name = "new name"  # name 属性可读写
> ///     print(counter.value)  # value 属性只读
> #[pyclass]
> struct Counter{
>     #[pyo3(get, set)]
>     name: String,
>     value: i64,
> }
>
> #[pymethod]
> impl Counter{
>     #[new]
>     #[pyo3(signature=(value=0,*,name="counter"))]
>     fn new(value: i64, name:&str) -> Self{
>         Self{
>             name: name.to_owned(),
>             value,
>         }       
>     }
> }
> 
> #[pymodule]
> fn example(m: &Bound<'_, PyModule>) -> PyResult<()> {
>     m.add_function(wrap_pyfunction!(add,m)?)?;
>     Ok(())
> }
> ```
