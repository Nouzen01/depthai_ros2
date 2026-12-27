#!/usr/bin/env python3
# coding=utf-8

import json

class ClassStatsParser:
    """类别统计数据解析器工具类"""
    
    @staticmethod
    def parse_stats_message(msg_data):
        """
        解析类别统计消息
        
        Args:
            msg_data (str): JSON格式的消息数据
            
        Returns:
            dict: 解析后的数据，包含:
                - timestamp: 时间戳
                - total_objects: 总目标数量
                - class_data: 每个类别的详细信息 {label_id: {'name': str, 'count': int}}
        """
        try:
            data = json.loads(msg_data)
            
            result = {
                'timestamp': data.get('timestamp', 0),
                'total_objects': data.get('total_objects', 0),
                'class_data': {}
            }
            
            class_counts = data.get('class_counts', {})
            for label_id, class_info in class_counts.items():
                result['class_data'][int(label_id)] = {
                    'name': class_info.get('name', 'unknown'),
                    'count': class_info.get('count', 0)
                }
            
            return result
            
        except json.JSONDecodeError:
            return None
        except Exception:
            return None

    @staticmethod
    def get_count_by_label(parsed_data, label_id):
        """
        根据标签号获取数量
        
        Args:
            parsed_data (dict): 解析后的数据
            label_id (int): 标签号
            
        Returns:
            int: 该标签的数量，如果不存在返回0
        """
        if parsed_data and 'class_data' in parsed_data:
            return parsed_data['class_data'].get(label_id, {}).get('count', 0)
        return 0

    @staticmethod
    def get_count_by_name(parsed_data, name):
        """
        根据类别名称获取数量
        
        Args:
            parsed_data (dict): 解析后的数据
            name (str): 类别名称
            
        Returns:
            int: 该类别的数量，如果不存在返回0
        """
        if parsed_data and 'class_data' in parsed_data:
            for class_info in parsed_data['class_data'].values():
                if class_info.get('name') == name:
                    return class_info.get('count', 0)
        return 0

    @staticmethod
    def get_all_counts(parsed_data):
        """
        获取所有类别的数量
        
        Args:
            parsed_data (dict): 解析后的数据
            
        Returns:
            dict: {label_id: count} 格式的字典
        """
        if parsed_data and 'class_data' in parsed_data:
            return {label_id: info['count'] for label_id, info in parsed_data['class_data'].items()}
        return {}

    @staticmethod
    def get_all_names_and_counts(parsed_data):
        """
        获取所有类别的名称和数量
        
        Args:
            parsed_data (dict): 解析后的数据
            
        Returns:
            dict: {name: count} 格式的字典
        """
        if parsed_data and 'class_data' in parsed_data:
            return {info['name']: info['count'] for info in parsed_data['class_data'].values()}
        return {}


# 使用示例
if __name__ == '__main__':
    # 示例JSON数据
    example_json = '''
    {
        "timestamp": 1690728000.123,
        "total_objects": 3,
        "class_counts": {
            "0": {"name": "duck", "count": 2},
            "1": {"name": "dog", "count": 1}
        }
    }
    '''
    
    # 解析数据
    parsed = ClassStatsParser.parse_stats_message(example_json)
    
    if parsed:
        print("解析成功:")
        print(f"时间戳: {parsed['timestamp']}")
        print(f"总目标数: {parsed['total_objects']}")
        print(f"类别详情: {parsed['class_data']}")
        
        # 获取特定标签的数量
        duck_count = ClassStatsParser.get_count_by_label(parsed, 0)
        dog_count = ClassStatsParser.get_count_by_label(parsed, 1)
        print(f"鸭子数量: {duck_count}")
        print(f"狗数量: {dog_count}")
        
        # 根据名称获取数量
        duck_count_by_name = ClassStatsParser.get_count_by_name(parsed, "duck")
        print(f"按名称获取鸭子数量: {duck_count_by_name}")
        
        # 获取所有数量
        all_counts = ClassStatsParser.get_all_counts(parsed)
        print(f"所有标签数量: {all_counts}")
        
        # 获取所有名称和数量
        name_counts = ClassStatsParser.get_all_names_and_counts(parsed)
        print(f"所有名称数量: {name_counts}")
    else:
        print("解析失败")
