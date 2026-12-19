import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:sqflite/sqflite.dart' show getDatabasesPath;

import 'definition_json.dart';
import 'src/rust/api/definition.dart';
import 'src/rust/api/exam.dart';
import 'src/rust/api/reader.dart';
import 'src/rust/api/scanner.dart';
import 'storage.dart';

/// One exam the instructor added, with its sheets.
class ExamEntry {
  ExamEntry({required this.stored, required this.info});

  final StoredExam stored;
  final ExamInfo info;
  final List<SheetRecord> sheets = [];
  Future<ExamReader>? _reader;

  String get id => stored.id;
  int get rosterSize => stored.roster.length;
  String get title => info.courseName ?? info.course ?? 'Sınav';

  /// "Final · Grup A" — how the exam is told apart inside its course.
  String get label => [
    info.examKind ?? 'Sınav',
    if (info.group != null) 'Grup ${info.group}',
  ].join(' · ');

  /// "2025-2026 Bahar · 10/04/2026 - 11.00"
  String get subtitle => [
    [info.academicYear, info.term].whereType<String>().join(' '),
    info.date,
  ].whereType<String>().where((s) => s.isNotEmpty).join(' · ');

  /// Maximum score per printed question id, from the file or the instructor.
  Map<String, String> get maximums => {
    for (final q in info.questions)
      if ((q.maximumScore ?? stored.maximums[q.id]) != null)
        q.id: (q.maximumScore ?? stored.maximums[q.id])!,
  };

  /// Some question has no maximum score yet (it is not printed on the
  /// sheet): its PÇ are shown in points until the instructor enters it.
  bool get maximumsMissing => info.questions.any((q) => q.maximumScore == null);

  /// Some question's PÇ could not be read off the sheet: its score reaches no
  /// PÇ until the instructor fills the mapping in.
  bool get outcomesMissing => info.questions.any((q) => q.outcomes.isEmpty);

  /// "S2, S5" — the questions whose PÇ is still missing.
  String get missingOutcomeQuestions => [
    for (final q in info.questions)
      if (q.outcomes.isEmpty) q.id,
  ].join(', ');

  /// Exam details the instructor may still fill in after scanning started.
  bool get detailsMissing =>
      maximumsMissing || outcomesMissing || info.examKind == null;

  /// The reader loads the recognizer model, so it is built on first use.
  Future<ExamReader> reader() => _reader ??= _createReader(stored);

  static Future<ExamReader> _createReader(StoredExam stored) async {
    final assets = await BundledAssets.load();
    final maximumScores = [
      for (final e in stored.maximums.entries)
        MaximumScore(question: e.key, value: e.value),
    ];
    if (stored.definition != null) {
      return ExamReader.fromDefinition(
        templateJson: assets.templateJson,
        templatePng: assets.templatePng,
        modelOnnx: assets.model,
        lightModelOnnx: assets.lightModel,
        ocrModel: assets.ocrModel,
        ocrKeys: assets.ocrKeys,
        definition: definitionFromJson(stored.definition!),
        maximumScores: maximumScores,
        roster: stored.roster,
      );
    }
    return ExamReader.newInstance(
      templateJson: assets.templateJson,
      templatePng: assets.templatePng,
      modelOnnx: assets.model,
      lightModelOnnx: assets.lightModel,
      ocrModel: assets.ocrModel,
      ocrKeys: assets.ocrKeys,
      examDocx: stored.docx,
      maximumScores: [
        for (final e in stored.maximums.entries)
          MaximumScore(question: e.key, value: e.value),
      ],
      roster: stored.roster,
    );
  }
}

/// A course with its exams, newest first.
class CourseEntry {
  CourseEntry(this.stored);

  StoredCourse stored;
  final List<ExamEntry> exams = [];

  String get id => stored.id;
  String get code => stored.code;

  /// The class list: the one its exams were given (they share it).
  List<RosterStudent> get roster =>
      exams
          .map((e) => e.stored.roster)
          .where((r) => r.isNotEmpty)
          .firstOrNull ??
      const [];

  /// The name the instructor typed, or the one read from an exam's Word file.
  String? get name =>
      stored.name ??
      exams.map((e) => e.info.courseName).whereType<String>().firstOrNull;

  int get sheetCount => exams.fold(0, (n, e) => n + e.sheets.length);
  int get pendingCount =>
      exams.fold(0, (n, e) => n + e.sheets.where((s) => !s.confirmed).length);
}

/// Course codes are written without spaces and in capitals ("bilm 374" =
/// "BİLM374").
String normalizeCourseCode(String code) {
  final compact = code.replaceAll(RegExp(r'\s+'), '');
  return compact.replaceAll('i', 'İ').replaceAll('ı', 'I').toUpperCase();
}

/// How course codes are compared: also a plain I and a dotted İ are the same
/// (a Word file typed on a non-Turkish keyboard says "BILM374", the sheet
/// "BİLM374").
String courseKey(String code) => normalizeCourseCode(code).replaceAll('I', 'İ');

/// Why an exam's Word file cannot be added to [course], or null if it can.
String? courseMismatch(CourseEntry course, ExamInfo info) {
  final code = info.courseCode;
  if (code == null || courseKey(code) == courseKey(course.code)) return null;
  return 'Bu Word dosyası $code dersine ait; seçili ders ${course.code}.';
}

class AppState extends ChangeNotifier {
  Storage? _storage;
  final List<CourseEntry> courses = [];
  int correctionCount = 0;

  Storage get storage => _storage!;

  /// Every exam of every course.
  List<ExamEntry> get exams => [for (final c in courses) ...c.exams];

  /// Restores saved courses, exams and sheets.
  Future<void> load() async {
    _storage = await Storage.open();
    courses
      ..clear()
      ..addAll([for (final c in await storage.courses()) CourseEntry(c)]);
    for (final stored in await storage.exams()) {
      final info = await examInfo(stored);
      final entry = ExamEntry(stored: stored, info: info);
      entry.sheets.addAll(await storage.sheets(stored.id));
      var course = courses.where((c) => c.id == stored.courseId).firstOrNull;
      if (course == null) {
        // Saved before courses existed: file it under its Word course code.
        course = await _courseFor(info.courseCode ?? 'DİĞER', info.courseName);
        await storage.moveExam(stored.id, course.id);
      }
      course.exams.add(entry);
    }
    correctionCount = await storage.correctionCount();
    developer = File(await _developerFlag()).existsSync();
    notifyListeners();
  }

  /// Shows the test tools (test recordings, diagnostics); switched by a long
  /// press on the home page's title.
  bool developer = false;

  static Future<String> _developerFlag() async =>
      '${(await getApplicationDocumentsDirectory()).path}/gelistirici';

  Future<void> toggleDeveloper() async {
    final flag = File(await _developerFlag());
    developer = !developer;
    if (developer) {
      await flag.writeAsString('1');
    } else if (flag.existsSync()) {
      await flag.delete();
    }
    notifyListeners();
  }

  /// Names a course (the name read off a sheet may have lost its spaces).
  Future<void> renameCourse(CourseEntry course, String name) async {
    final trimmed = name.trim();
    final stored = course.stored;
    course.stored = StoredCourse(
      id: stored.id,
      code: stored.code,
      name: trimmed.isEmpty ? null : trimmed,
      createdAt: stored.createdAt,
    );
    await storage.renameCourse(stored.id, course.stored.name);
    notifyListeners();
  }

  /// Copies the database to the app's folder on the shared storage
  /// (`Android/data/<package>/files`), where a computer reaches it over USB.
  /// Returns the folder, or null where there is none.
  Future<String?> exportDatabase() async {
    final target = await getExternalStorageDirectory();
    if (target == null) return null;
    final source = '${await getDatabasesPath()}/sinav_okuyucu.db';
    for (final suffix in ['', '-wal', '-shm']) {
      final file = File('$source$suffix');
      if (file.existsSync()) {
        await file.copy('${target.path}/sinav_okuyucu.db$suffix');
      }
    }
    return target.path;
  }

  /// Gives every exam of the course the class list; sheets whose number is
  /// on it get the student's name.
  Future<void> setCourseRoster(
    CourseEntry course,
    List<RosterStudent> roster,
  ) async {
    final names = {for (final s in roster) s.number: s.name};
    for (final (index, exam) in course.exams.indexed.toList()) {
      final old = exam.stored;
      final stored = StoredExam(
        id: old.id,
        courseId: old.courseId,
        createdAt: old.createdAt,
        docx: old.docx,
        maximums: old.maximums,
        roster: roster,
        definition: old.definition,
      );
      await storage.updateRoster(old.id, roster);
      final updated = ExamEntry(stored: stored, info: exam.info);
      for (final record in exam.sheets) {
        final r = record.result;
        final name = names[r.studentNumber];
        if (name == null || name == r.studentName) {
          updated.sheets.add(record);
          continue;
        }
        final again = SheetRecord(
          id: record.id,
          createdAt: record.createdAt,
          confirmed: record.confirmed,
          result: SheetResult(
            sheetId: r.sheetId,
            pageFound: r.pageFound,
            studentNumber: r.studentNumber,
            studentName: name,
            cells: r.cells,
            issues: r.issues,
            outcomes: r.outcomes,
            requiresReview: r.requiresReview,
          ),
        );
        await storage.saveSheet(old.id, again);
        updated.sheets.add(again);
      }
      course.exams[index] = updated;
    }
    notifyListeners();
  }

  /// What the app shows for a stored exam, from its Word file or from the
  /// definition recognised on the sheet.
  static Future<ExamInfo> examInfo(StoredExam stored) async =>
      stored.definition != null
      ? definitionInfo(definition: definitionFromJson(stored.definition!))
      : await inspectExam(docx: stored.docx);

  /// The saved exam a recognised sheet belongs to: same course code, kind,
  /// group and term (fields that could not be read are not compared) and the
  /// same questions. The PÇ of a question are read off each sheet anew and
  /// one may be read otherwise (a midterm was saved twice over "PÇ2-PÇ5"
  /// read for "PÇ2-PÇ5-PÇ11"): the exam with the same PÇ is taken first,
  /// else the only one with the same questions. Null when no exam or more
  /// than one fits (groups A and B with the group unread): then the sheet
  /// starts an exam of its own rather than being filed under a guess.
  ExamEntry? examFor(ExamDefinition definition) {
    final code = definition.courseCode;
    if (code == null) return null;
    final course = courses
        .where((c) => courseKey(c.code) == courseKey(code))
        .firstOrNull;
    bool same(String? a, String? b) => a == null || b == null || a == b;
    final fitting = (course?.exams ?? const <ExamEntry>[])
        .where(
          (e) =>
              same(e.info.examKind, definition.examKind) &&
              same(e.info.group, definition.group) &&
              same(e.info.academicYear, definition.academicYear) &&
              same(e.info.term, definition.term) &&
              _sameQuestionIds(e.info.questions, definition.questions),
        )
        .toList();
    final samePc = fitting
        .where((e) => _sameQuestions(e.info.questions, definition.questions))
        .toList();
    if (samePc.length == 1) return samePc.single;
    return fitting.length == 1 ? fitting.single : null;
  }

  /// The same question columns, whatever their PÇ.
  static bool _sameQuestionIds(
    List<QuestionInfo> saved,
    List<DefinedQuestion> read,
  ) {
    final a = saved.map((q) => q.id.toUpperCase()).toSet();
    final b = read.map((q) => q.printedId.toUpperCase()).toSet();
    return saved.length == read.length &&
        a.length == b.length &&
        a.containsAll(b);
  }

  /// The same question columns, each with the same PÇ.
  static bool _sameQuestions(
    List<QuestionInfo> saved,
    List<DefinedQuestion> read,
  ) {
    if (saved.length != read.length) return false;
    String key(String id, List<String> outcomes) {
      final pcs = outcomes.map(normalizeOutcome).toSet().toList()..sort();
      return '${id.toUpperCase()}:${pcs.join(',')}';
    }

    final a = saved.map((q) => key(q.id, q.outcomes)).toSet();
    final b = read.map((q) => key(q.printedId, q.outcomes)).toSet();
    return a.length == b.length && a.containsAll(b);
  }

  /// Saves an exam recognised on its first sheet, under its course (created
  /// from the course code when new). Scanning can start right away; what the
  /// sheet does not say (maximum scores) is filled in later.
  Future<ExamEntry> createDetectedExam(ExamDefinition definition) async {
    final course = await _courseFor(
      definition.courseCode ?? 'DİĞER',
      definition.courseName,
    );
    final stored = StoredExam(
      id: DateTime.now().microsecondsSinceEpoch.toString(),
      courseId: course.id,
      createdAt: DateTime.now(),
      docx: Uint8List(0),
      maximums: const {},
      roster: course.roster,
      definition: definitionToJson(definition),
    );
    final entry = ExamEntry(stored: stored, info: await examInfo(stored));
    await entry
        .reader(); // fails here, before saving, if the exam is incomplete
    await storage.insertExam(stored);
    course.exams.insert(0, entry);
    notifyListeners();
    return entry;
  }

  /// Applies what the instructor changed in a recognised exam (course code,
  /// kind, group, PÇ, maximum scores) and works out the PÇ results of its
  /// sheets again. Returns the exam as it is now.
  Future<ExamEntry> updateDetectedExam(
    ExamEntry exam,
    ExamDefinition definition,
  ) async {
    final old = exam.stored;
    final from = courses.firstWhere((c) => c.exams.contains(exam));
    final to = await _courseFor(
      definition.courseCode ?? from.code,
      definition.courseName,
    );
    final stored = StoredExam(
      id: old.id,
      courseId: to.id,
      createdAt: old.createdAt,
      docx: old.docx,
      maximums: old.maximums,
      roster: old.roster,
      definition: definitionToJson(definition),
    );
    final updated = ExamEntry(stored: stored, info: await examInfo(stored));
    final reader = await updated.reader();
    for (final record in exam.sheets) {
      final redone = await reader.confirmSheet(
        sheetId: record.id,
        values: [
          for (final c in record.result.cells)
            if (record.confirmed || c.accepted)
              FieldValue(field: c.field, value: c.value, region: c.region),
        ],
      );
      final r = record.result;
      // Only the PÇ results change; what was read stays as it was. A score
      // above a maximum entered just now sends the sheet back to review:
      // it was accepted against the stand-in maximum.
      final over = redone.issues
          .where((i) => i.reason == 'score_exceeds_maximum')
          .toList();
      final result = SheetResult(
        sheetId: r.sheetId,
        pageFound: r.pageFound,
        studentNumber: r.studentNumber,
        studentName: r.studentName,
        cells: r.cells,
        issues: [
          ...r.issues.where((i) => i.reason != 'score_exceeds_maximum'),
          ...over,
        ],
        outcomes: redone.outcomes,
        requiresReview: r.requiresReview || over.isNotEmpty,
      );
      final again = SheetRecord(
        id: record.id,
        createdAt: record.createdAt,
        confirmed: record.confirmed && over.isEmpty,
        result: result,
      );
      await storage.saveSheet(stored.id, again);
      updated.sheets.add(again);
    }
    await storage.updateDefinition(stored.id, stored.definition!);
    if (to != from) await storage.moveExam(stored.id, to.id);
    final index = from.exams.indexOf(exam);
    from.exams.removeAt(index);
    to.exams.insert(to == from ? index : 0, updated);
    notifyListeners();
    return updated;
  }

  SheetScanner? _scanner;

  /// Recognises the exam on a sheet shown to the camera; built on first use
  /// (it loads the printed-text model).
  Future<SheetScanner> scanner() async {
    if (_scanner != null) return _scanner!;
    final assets = await BundledAssets.load();
    return _scanner = await SheetScanner.newInstance(
      templateJson: assets.templateJson,
      templatePng: assets.templatePng,
      ocrModel: assets.ocrModel,
      ocrKeys: assets.ocrKeys,
    );
  }

  Future<CourseEntry> _courseFor(String code, String? name) async {
    final normalized = normalizeCourseCode(code);
    return courses
            .where((c) => courseKey(c.code) == courseKey(normalized))
            .firstOrNull ??
        await createCourse(code: normalized, name: name);
  }

  /// Adds a course; the code must be new.
  Future<CourseEntry> createCourse({required String code, String? name}) async {
    final normalized = normalizeCourseCode(code);
    if (normalized.isEmpty) throw ArgumentError('Ders kodu boş olamaz.');
    if (courses.any((c) => courseKey(c.code) == courseKey(normalized))) {
      throw StateError('$normalized dersi zaten var.');
    }
    final trimmed = name?.trim();
    final course = CourseEntry(
      StoredCourse(
        id: DateTime.now().microsecondsSinceEpoch.toString(),
        code: normalized,
        name: trimmed == null || trimmed.isEmpty ? null : trimmed,
        createdAt: DateTime.now(),
      ),
    );
    await storage.insertCourse(course.stored);
    courses
      ..add(course)
      ..sort((a, b) => a.code.compareTo(b.code));
    notifyListeners();
    return course;
  }

  /// Deletes the course with all its exams and sheets.
  Future<void> deleteCourse(CourseEntry course) async {
    await storage.deleteCourse(course.id);
    courses.remove(course);
    notifyListeners();
  }

  /// Validates the exam by building its reader, then saves it in [course].
  Future<ExamEntry> createExam({
    required CourseEntry course,
    required Uint8List docx,
    required Map<String, String> maximums,
    required List<RosterStudent> roster,
  }) async {
    final info = await inspectExam(docx: docx);
    final mismatch = courseMismatch(course, info);
    if (mismatch != null) throw StateError(mismatch);
    final stored = StoredExam(
      id: DateTime.now().microsecondsSinceEpoch.toString(),
      courseId: course.id,
      createdAt: DateTime.now(),
      docx: docx,
      maximums: maximums,
      roster: roster,
    );
    final entry = ExamEntry(stored: stored, info: info);
    await entry
        .reader(); // fails here, before saving, if the exam is incomplete
    await storage.insertExam(stored);
    course.exams.insert(0, entry);
    notifyListeners();
    return entry;
  }

  Future<void> deleteExam(ExamEntry exam) async {
    await storage.deleteExam(exam.id);
    for (final course in courses) {
      course.exams.remove(exam);
    }
    notifyListeners();
  }

  Future<void> saveSheet(ExamEntry exam, SheetRecord record) async {
    await storage.saveSheet(exam.id, record);
    exam.sheets.removeWhere((s) => s.id == record.id);
    exam.sheets.insert(0, record);
    notifyListeners();
  }

  Future<void> deleteSheet(ExamEntry exam, SheetRecord record) async {
    await storage.deleteSheet(record.id);
    exam.sheets.removeWhere((s) => s.id == record.id);
    notifyListeners();
  }

  Future<void> addCorrections(List<Correction> corrections) async {
    if (corrections.isEmpty) return;
    await storage.addCorrections(corrections);
    correctionCount += corrections.length;
    notifyListeners();
  }
}

final appState = AppState();

/// Sheet template and recognizer models shipped with the app.
class BundledAssets {
  BundledAssets._(
    this.templateJson,
    this.templatePng,
    this.model,
    this.lightModel,
    this.ocrModel,
    this.ocrKeys,
  );

  final String templateJson;
  final Uint8List templatePng;
  final Uint8List model;

  /// The light-normalized model, which reads first.
  final Uint8List lightModel;

  /// The printed-text reader, which checks each sheet's course code.
  final Uint8List ocrModel;
  final String ocrKeys;

  static BundledAssets? _cache;

  static Future<BundledAssets> load() async {
    return _cache ??= BundledAssets._(
      await rootBundle.loadString('assets/inonu-final-a.json'),
      (await rootBundle.load('assets/inonu-final-a.png')).buffer.asUint8List(),
      (await rootBundle.load('assets/digit-crnn-v4.onnx')).buffer.asUint8List(),
      (await rootBundle.load('assets/digit-crnn-v5b.onnx')).buffer
          .asUint8List(),
      (await rootBundle.load('assets/ppocr-v4-rec.onnx')).buffer.asUint8List(),
      await rootBundle.loadString('assets/ppocr-v4-rec.keys.txt'),
    );
  }
}

/// `PÇ1` however it was written (`pç 01`, `PC1`), as the Rust side names it.
String normalizeOutcome(String outcome) {
  final m = RegExp(r'^\s*[Pp][ÇçCc]\s*0*(\d+)\s*$').firstMatch(outcome);
  return m == null ? outcome.trim() : 'PÇ${m.group(1)}';
}

/// What a roster file gave: the students, and the lines that look like a
/// student but could not be read, so they are not lost without a word.
class RosterFile {
  RosterFile(this.students, this.unread, this.duplicates);

  final List<RosterStudent> students;

  /// Lines with a number that is not a student number (Excel's `1,00E+10`).
  final List<String> unread;

  /// Numbers listed more than once; the first line is kept.
  final List<String> duplicates;
}

/// The fields of one CSV line: `;`, tab or `,` separated, `"quoted, text"`
/// kept whole.
List<String> _fields(String line) {
  final separator = line.contains(';')
      ? ';'
      : line.contains('\t')
      ? '\t'
      : ',';
  final fields = <String>[];
  final field = StringBuffer();
  var quoted = false;
  for (var i = 0; i < line.length; i++) {
    final c = line[i];
    if (c == '"') {
      if (quoted && i + 1 < line.length && line[i + 1] == '"') {
        field.write('"');
        i++;
      } else {
        quoted = !quoted;
      }
    } else if (c == separator && !quoted) {
      fields.add(field.toString().trim());
      field.clear();
    } else {
      field.write(c);
    }
  }
  fields.add(field.toString().trim());
  return fields;
}

/// A student number as a spreadsheet may write it: spaces and a trailing
/// `.0` dropped. Null when it is no student number (too short to be one).
String? _studentNumber(String field) {
  final compact = field
      .replaceAll(RegExp(r'\s+'), '')
      .replaceAll(RegExp(r'[.,]0+$'), '');
  return RegExp(r'^\d{5,}$').hasMatch(compact) ? compact : null;
}

/// Parses a roster file: one student per line with a number and a name in
/// any column order (`number;name`, `Sıra;Numara;Ad Soyad`, quoted CSV). A
/// header line names the name columns (`Adı;Soyadı`); without one the first
/// text column is the name.
RosterFile readRoster(String text) {
  final students = <RosterStudent>[];
  final unread = <String>[];
  final duplicates = <String>[];
  List<int>? nameColumns;
  for (final raw in const LineSplitter().convert(
    text.replaceAll('\uFEFF', ''),
  )) {
    final line = raw.trim();
    if (line.isEmpty) continue;
    final fields = _fields(line);
    final numberAt = fields.indexWhere((f) => _studentNumber(f) != null);
    if (numberAt < 0) {
      if (fields.any((f) => RegExp(r'\d').hasMatch(f))) {
        // A number a spreadsheet mangled (`1,00E+10`): its digits are lost.
        if (fields.any((f) => RegExp(r'[A-Za-zÇĞİÖŞÜçğıöşü]{2}').hasMatch(f))) {
          unread.add(line);
        }
        continue;
      }
      // A header: the columns that hold the name.
      final names = [
        for (final (i, f) in fields.indexed)
          if (RegExp(r'ad|isim', caseSensitive: false).hasMatch(f) &&
              !RegExp(r'no|numara|sıra', caseSensitive: false).hasMatch(f))
            i,
      ];
      if (names.isNotEmpty) nameColumns = names;
      continue;
    }
    final number = _studentNumber(fields[numberAt])!;
    final columns =
        nameColumns ??
        [
          for (final (i, f) in fields.indexed)
            if (i != numberAt && RegExp(r'\p{L}', unicode: true).hasMatch(f)) i,
        ].take(1).toList();
    final name = [
      for (final i in columns)
        if (i < fields.length && i != numberAt) fields[i],
    ].where((f) => f.isNotEmpty).join(' ').trim();
    if (name.isEmpty) continue;
    if (students.any((s) => s.number == number)) {
      duplicates.add(number);
      continue;
    }
    students.add(RosterStudent(number: number, name: name));
  }
  return RosterFile(students, unread, duplicates);
}

/// The students of a roster file (see [readRoster]).
List<RosterStudent> parseRoster(String text) => readRoster(text).students;
