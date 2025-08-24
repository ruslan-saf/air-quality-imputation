#!/usr/bin/env python3
"""
DEVELOPER ONLY SCRIPT - Data transferring from raw data to SQLite database.
Converted from an_1_get_data.ipynb

This script is intended for developers who need to transfer raw data files (Excel, HTML) 
into the air_quality_data.sqlite database. Regular users should start from script 02_prepare_data.py
which works with the already created database.

Usage: python dev_get_data.py

Note: This script is NOT included in the main pipeline (00_run_all.py)
"""

import os
import pandas as pd
import sqlite3
from datetime import datetime, timedelta
import warnings

def adjust_time(original_time):
    """Корректировка времени (минус 3 часа)"""
    corrected_time = datetime.strptime(original_time, "%Y-%m-%d %H:%M:%S") - timedelta(hours=3)
    return corrected_time.strftime("%Y-%m-%d %H:%M:%S")

def process_file(file_path, cursor, conn):
    """Обработка Excel файла и добавление данных в БД"""
    # Извлечение app_id из названия файла
    file_name = os.path.basename(file_path)
    app_id = int(file_name.split("_")[0])
    
    # Чтение данных из Excel
    try:
        data = pd.read_excel(file_path, engine="openpyxl")
    except Exception as e:
        print(f"Ошибка при чтении файла {file_path}: {e}")
        return
    
    # Переименование столбцов для соответствия структуре базы данных
    column_mapping = {
        "Date": "date",
        "AirTemperature(℃)( )": "air_temperature",
        "AirHumidity(%RH)( )": "air_humidity",
        "温度（℃）( )": "air_temperature",  # Китайский эквивалент температуры
        "湿度（%RH）( )": "air_humidity",   # Китайский эквивалент влажности
        "PM2.5(ug/m³)": "pm2_5",
        "PM10(ug/m³)": "pm10",
        "CO(ppb)": "co",
        "SO₂(ppb)": "so2",
        "SO2(ppb)": "so2",
        "NO₂(ppb)": "no2",
        "NO2(ppb)": "no2",
        "O₃(ppb)": "o3",
        "O3(ppb)": "o3"
    }
    
    # Переименование столбцов
    data.rename(columns=column_mapping, inplace=True)
    
    # Проверка наличия всех необходимых столбцов
    required_columns = list(column_mapping.values())
    for col in ["date", "air_temperature", "air_humidity", "pm2_5", "pm10", "co", "so2", "no2", "o3"]:
        if col not in data.columns:
            print(f"Столбец '{col}' отсутствует в файле: {file_path}")
            return

    # Корректировка времени в столбце "date"
    data["date"] = data["date"].apply(adjust_time)
    
    # Добавление столбца app_id
    data["app_id"] = app_id
    
    # Удаление дубликатов в пределах одного файла
    data = data.drop_duplicates()
    
    inserted_count = 0  # счетчик успешно добавленных строк
    declined_count = 0  # счетчик отклоненных строк
    
    # Добавление данных в базу данных
    for _, row in data.iterrows():
        try:
            cursor.execute("""
            INSERT INTO air_quality (
                app_id, date, air_temperature, air_humidity,
                pm2_5, pm10, co, so2, no2, o3
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                row["app_id"], row["date"], row["air_temperature"],
                row["air_humidity"], row["pm2_5"], row["pm10"],
                row["co"], row["so2"], row["no2"], row["o3"]
            ))
            inserted_count += 1
        except sqlite3.IntegrityError:
            # Игнорировать записи, которые уже есть в базе данных
            declined_count += 1
            pass

    conn.commit()
    print(f"Файл {file_path} обработан, добавлено строк: {inserted_count}")
    print(f"Отклонено строк: {declined_count}")

def process_html_file(file_path, cursor, conn):
    """Обработка HTML файла и добавление данных в БД"""
    # Извлечение app_id из названия файла
    file_name = os.path.basename(file_path)
    try:
        app_id = int(file_name.split("_")[0])
    except Exception as e:
        print(f"Ошибка извлечения app_id из имени файла {file_name}: {e}")
        return

    # Чтение HTML-таблицы (используем первую найденную таблицу)
    try:
        tables = pd.read_html(file_path, flavor="bs4")
        if not tables:
            print(f"Нет таблиц в файле: {file_path}")
            return
        data = tables[0]
    except Exception as e:
        print(f"Ошибка при чтении HTML файла {file_path}: {e}")
        return

    # Проверяем, что таблица содержит как минимум 9 столбцов и оставляем нужные
    if data.shape[1] < 9:
        print(f"Некорректное количество столбцов в HTML файле {file_path}")
        return

    data = data.iloc[:, :9]
    data.columns = [
        "date", "air_temperature", "air_humidity", "pm2_5",
        "pm10", "co", "so2", "no2", "o3"
    ]

    # Добавление столбца app_id
    data["app_id"] = app_id

    # Удаление дубликатов
    data = data.drop_duplicates()

    inserted_count = 0  # счетчик успешно добавленных строк
    declined_count = 0  # счетчик отклоненных строк

    # Добавление данных в базу данных
    for _, row in data.iterrows():
        try:
            cursor.execute("""
                INSERT INTO air_quality (
                    app_id, date, air_temperature, air_humidity,
                    pm2_5, pm10, co, so2, no2, o3
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                row["app_id"], row["date"], row["air_temperature"],
                row["air_humidity"], row["pm2_5"], row["pm10"],
                row["co"], row["so2"], row["no2"], row["o3"]
            ))
            inserted_count += 1
        except sqlite3.IntegrityError:
            declined_count += 1
            continue

    conn.commit()
    print(f"HTML файл {file_path} обработан, добавлено строк: {inserted_count}")
    print(f"Отклонено строк: {declined_count}")

def main():
    """Основная функция"""
    print("🔄 TRANSFERRING RAW DATA TO SQLITE DATABASE")
    print("=" * 60)
    
    # Путь к папке с файлами Excel
    path_to_data = r"C:\Users\ruslan\Documents\GitHub\air_mon_get\data_from_web"
    # Название базы данных
    db_path = r"C:\Users\ruslan\Documents\GitHub\air_mon_get\air_quality_data.sqlite"

    # Установка соединения с базой данных SQLite
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Создание таблицы, если она еще не существует
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS air_quality (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        app_id INTEGER,
        date TEXT,
        air_temperature REAL,
        air_humidity REAL,
        pm2_5 REAL,
        pm10 REAL,
        co REAL,
        so2 REAL,
        no2 REAL,
        o3 REAL,
        UNIQUE(app_id, date, air_temperature, air_humidity, pm2_5, pm10, co, so2, no2, o3)
    )
    """)
    conn.commit()

    # Подавление предупреждений openpyxl
    warnings.filterwarnings(
        "ignore", 
        message="Workbook contains no default style, apply openpyxl's default"
    )

    # Поиск и обработка всех файлов Excel в папке
    for root, _, files in os.walk(path_to_data):
        for file in files:
            if file.endswith(".xlsx"):
                print(f"Обработка файла: {file}")
                process_file(os.path.join(root, file), cursor, conn)
            elif file.endswith(".html"):
                print(f"Обработка HTML файла: {file}")
                process_html_file(os.path.join(root, file), cursor, conn)

    # Проверка уникальности данных
    print("\n📊 ПРОВЕРКА УНИКАЛЬНОСТИ ДАННЫХ")
    print("-" * 40)
    
    cursor.execute("SELECT COUNT(*) FROM air_quality")
    total_rows = cursor.fetchone()[0]

    cursor.execute("""
    SELECT COUNT(*)
    FROM (
        SELECT DISTINCT app_id, date, air_temperature, air_humidity, pm2_5, pm10, co, so2, no2, o3
        FROM air_quality
    )
    """)
    unique_rows = cursor.fetchone()[0]

    print(f"Всего записей: {total_rows}")
    print(f"Уникальных записей: {unique_rows}")

    # Закрытие соединения с базой данных
    conn.close()

    print("\n✅ Raw data successfully processed, time corrected and transferred to SQLite database.")

if __name__ == "__main__":
    main() 