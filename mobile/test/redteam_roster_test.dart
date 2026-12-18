// RED TEAM: roster parsing, course codes and exam matching. Each test states
// the expected behaviour; a failure is a reproduced finding.
// Run from mobile/: flutter test test/redteam_roster_test.dart

import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:sinav_okuyucu/app_state.dart';
import 'package:sinav_okuyucu/src/rust/api/definition.dart';
import 'package:sinav_okuyucu/src/rust/api/exam.dart';
import 'package:sinav_okuyucu/storage.dart';

List<String> numbers(String text) =>
    parseRoster(text).map((s) => '${s.number}|${s.name}').toList();

void main() {
  test('BOM and CRLF', () {
    final got = numbers(
      '﻿10000000000;Ayşe Yılmaz\r\n10000000001;Can Demir\r\n',
    );
    print('BOM/CRLF -> $got');
    expect(got, ['10000000000|Ayşe Yılmaz', '10000000001|Can Demir']);
  });

  test('BOM before a header line', () {
    final got = numbers('﻿Numara;Ad Soyad\r\n10000000000;Ayşe Yılmaz\r\n');
    print('BOM header -> $got');
    expect(got, ['10000000000|Ayşe Yılmaz']);
  });

  test('quoted CSV (Excel / e-Devlet style export)', () {
    final got = numbers(
      '"Numara","Ad Soyad"\n"10000000000","Yılmaz, Ayşe"\n"10000000001","Can Demir"\n',
    );
    print('quoted CSV -> $got');
    expect(got.length, 2, reason: 'quoted students silently dropped: $got');
  });

  test('comma inside a quoted name keeps the name', () {
    final got = numbers('10000000000,"Yılmaz, Ayşe"\n');
    print('quoted name -> $got');
    expect(got, ['10000000000|Yılmaz, Ayşe']);
  });

  test('numbers with spaces or a trailing .0 (Excel) are kept', () {
    final got = numbers(
      '1000 000 0000;Ayşe Yılmaz\n10000000001.0;Can Demir\n1,00E+10;Ali Veli\n',
    );
    print('spaced / Excel numbers -> $got');
    // `1,00E+10` lost its digits in Excel: no number is made up for it, but
    // the line is reported, not dropped without a word.
    expect(got.length, 2, reason: 'students silently dropped: $got');
    expect(readRoster('1,00E+10;Ali Veli\n').unread, ['1,00E+10;Ali Veli']);
  });

  test('a row-number column first takes the row number as student number', () {
    final got = numbers(
      'Sıra;Numara;Ad Soyad\n1;10000000000;Ayşe Yılmaz\n2;10000000001;Can Demir\n',
    );
    print('row-number column -> $got');
    expect(got.first.startsWith('10000000000|'), isTrue, reason: '$got');
  });

  test('extra columns do not end up in the name', () {
    final got = numbers('10000000000;Ayşe Yılmaz;Bilgisayar Müh.;3\n');
    print('extra columns -> $got');
    expect(got, ['10000000000|Ayşe Yılmaz']);
  });

  test('duplicate numbers are reported or merged by the parser', () {
    final roster = parseRoster(
      '10000000000;Ayşe Yılmaz\n10000000001;Can Demir\n10000000000;Ayşe Yılmaz\n',
    );
    print('duplicates -> ${roster.map((s) => s.number).toList()}');
    // The Rust StudentRoster refuses duplicate numbers outright, so the exam
    // cannot be created with this roster.
    expect(roster.map((s) => s.number).toSet().length, roster.length);
  });

  test('empty name, empty number, whitespace-only', () {
    final got = numbers(';Ayşe\n10000000000;\n   ;   \n10000000002; \n');
    print('empties -> $got');
    expect(got, isEmpty);
  });

  test('course code: plain I and dotted İ are the same course', () {
    // parse_course (photo) writes BİLM374; a Word file typed on a non-Turkish
    // keyboard says BILM374.
    print(
      'BILM374 -> ${normalizeCourseCode('BILM374')}, BİLM374 -> ${normalizeCourseCode('BİLM374')}',
    );
    expect(courseKey('BILM374'), courseKey('BİLM374'));
  });

  ExamEntry entry(String id, ExamInfo info) => ExamEntry(
    stored: StoredExam(
      id: id,
      courseId: 'c',
      createdAt: DateTime(2026),
      docx: Uint8List(0),
      maximums: const {},
      roster: const [],
    ),
    info: info,
  );

  ExamInfo info({String? group, String kind = 'Vize', List<String>? pcs}) =>
      ExamInfo(
        courseCode: 'BİLM374',
        examKind: kind,
        group: group,
        academicYear: '2025-2026',
        term: 'Güz',
        questions: [
          for (final (i, pc) in (pcs ?? ['PÇ1', 'PÇ2']).indexed)
            QuestionInfo(id: 'S${i + 1}', outcomes: [pc]),
        ],
        warnings: const [],
        ready: false,
      );

  ExamDefinition sheet({String? group, List<String>? pcs}) => ExamDefinition(
    courseCode: 'BİLM374',
    examKind: 'Vize',
    group: group,
    academicYear: '2025-2026',
    term: 'Güz',
    questions: [
      for (final (i, pc) in (pcs ?? ['PÇ1', 'PÇ2']).indexed)
        DefinedQuestion(
          printedId: 'S${i + 1}',
          outcomes: [pc],
          left: 0,
          width: 1,
        ),
    ],
    pageWidth: 1,
    totalLeft: 0,
    totalWidth: 1,
  );

  AppState stateWith(List<ExamEntry> exams) {
    final state = AppState();
    final course = CourseEntry(
      StoredCourse(
        id: 'c',
        code: 'BİLM374',
        name: null,
        createdAt: DateTime(2026),
      ),
    );
    course.exams.addAll(exams);
    state.courses.add(course);
    return state;
  }

  test(
    'a group B sheet whose group did not read is not filed under group A',
    () {
      final a = entry('A', info(group: 'A'));
      final b = entry('B', info(group: 'B'));
      final state = stateWith([a, b]);
      final found = state.examFor(sheet(group: null));
      print('group unread -> ${found?.id}');
      expect(
        found,
        isNull,
        reason: 'taken for exam ${found?.id} although it may be B',
      );
    },
  );

  test(
    'a second midterm with another PÇ table is not filed under the first',
    () {
      final first = entry('vize1', info(pcs: ['PÇ1', 'PÇ2']));
      final state = stateWith([first]);
      final found = state.examFor(sheet(pcs: ['PÇ4', 'PÇ5', 'PÇ6']));
      print('vize 2 (3 questions, PÇ4-6) -> ${found?.id}');
      expect(
        found,
        isNull,
        reason: 'filed under ${found?.id} with its PÇ table',
      );
    },
  );
}
