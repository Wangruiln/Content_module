## 简介

本文件夹是用于内容生产平台内容数据特征处理、图片标签提取的工具集。

## 相关代码介绍

- **image_label/4_steps_titles.py**：通过4步为图片提取正确上下文和生成标题、标签

- **prompt.py**：包含了内容所有数据特征处理的prompt

- **comments.py**：直播评论的情感分析、高频词提取测试代码

- **save_label.py**：构建标签体系的代码

- **content_module/search_content.py**：想做成一个对比不同大模型效果的框架，目前只对实体词进行评分体系搭建

## 相关目录

- **/api_server**: http服务，目前为image_feature提供

- **/model**:想做成通用的大模型调用接口，目前没测试

