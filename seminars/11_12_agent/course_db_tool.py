"""
title: База данных курса
description: Сведения об организации курса «ИИ и машинное обучение»: оценивание, задания, итоговый проект, посещаемость, программа
version: 0.2
"""
import sqlite3

from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        db_path: str = Field(
            default="",
            description="Полный путь к файлу course.db на вашем компьютере",
        )

    def __init__(self):
        self.valves = self.Valves()

    def get_grading(self) -> str:
        """
        Вес каждого элемента контроля в итоговой оценке по курсу, в процентах:
        посещаемость, проверочные работы, практические задания, итоговый тест,
        итоговый проект. Вызывай, когда спрашивают вес или долю чего-либо в итоговой оценке.
        """
        return self._run("SELECT element, weight_percent, format, blocking FROM grading")

    def get_homework_deadline(self, number: int) -> str:
        """
        Тема и срок сдачи практического (домашнего) задания по его номеру.
        :param number: номер задания, от 1 до 4
        """
        return self._run(
            "SELECT number, title, deadline FROM homeworks WHERE number = ?", (number,)
        )

    def get_homework_scoring(self, number: int) -> str:
        """
        Как оценивается практическое (домашнее) задание: что сдавать, максимум баллов,
        вес в итоговой оценке и за что ставятся баллы.
        :param number: номер задания, от 1 до 4
        """
        head = self._run(
            "SELECT number, title, submission, max_points, weight_percent"
            " FROM homeworks WHERE number = ?",
            (number,),
        )
        parts = self._run(
            "SELECT part, max_points, rule FROM homework_scoring WHERE homework_number = ?"
            " ORDER BY max_points DESC",
            (number,),
        )
        return head + "\n\n" + parts

    def get_attendance_points(self, percent: int) -> str:
        """
        Сколько баллов из 10 дают за посещаемость при данной доле посещённых занятий.
        :param percent: доля посещённых занятий в процентах, от 0 до 100
        """
        return self._run(
            "SELECT points FROM attendance_scale WHERE share_from <= ? AND share_to >= ?",
            (percent, percent),
        )

    def get_project_deadlines(self) -> str:
        """
        Сроки итогового проекта: даты сдачи и защиты.
        """
        return self._run("SELECT date, time, task FROM project_deadlines")

    def get_project_scoring(self) -> str:
        """
        Из каких частей складывается оценка за итоговый проект и сколько процентов
        итоговой оценки даёт каждая часть. Общий вес проекта — в get_grading.
        """
        return self._run("SELECT part, max_percent, whose FROM project_scoring")

    def get_schedule(self) -> str:
        """
        Программа курса: темы лекций и семинаров по порядку, аудиторные проверочные работы.
        """
        return "\n\n".join(
            self._run(q)
            for q in (
                "SELECT number, title FROM lectures",
                "SELECT number, title, format FROM seminars",
                "SELECT number, lectures, duration_min, weight_percent FROM quizzes",
            )
        )

    def _run(self, sql, params=()):
        """Выполняет запрос и возвращает текст: сам запрос SQL и строки результата."""
        if not self.valves.db_path:
            raise ValueError("Не указан путь к course.db в настройках инструмента (db_path)")
        # mode=ro — база открывается только для чтения: изменить или удалить данные нельзя
        with sqlite3.connect(f"file:{self.valves.db_path}?mode=ro", uri=True) as con:
            cur = con.execute(sql, params)
            names = [d[0] for d in cur.description]
            rows = cur.fetchall()
        shown = sql
        for p in params:
            shown = shown.replace("?", repr(p), 1)
        lines = [f"Запрос: {shown}", "Результат:"]
        for i, r in enumerate(rows, 1):
            cells = ("(не указано)" if v is None else str(v) for v in r)
            lines.append(f"{i}) " + "; ".join(f"{n}: {v}" for n, v in zip(names, cells)))
        if not rows:
            lines.append("строк нет")
        return "\n".join(lines)
