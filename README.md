# pairwise-tetris-lockdelay-bag

## 领域

游戏、图形与多媒体

## 主题

俄罗斯方块锁定延迟与七袋随机

## 说明

锁定计时改物理时间、七袋预取加锁、消行结算单次提交。

初始状态下 `game/tetris.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
