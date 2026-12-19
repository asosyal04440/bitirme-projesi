import 'dart:convert';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:shadcn_ui/shadcn_ui.dart';

import '../app_state.dart';
import '../course_students.dart';
import 'sheet_review_page.dart';

/// Every student of the course with their PÇ in each exam and overall.
class StudentsTab extends StatefulWidget {
  const StudentsTab({super.key, required this.course});

  final CourseEntry course;

  @override
  State<StudentsTab> createState() => _StudentsTabState();
}

class _StudentsTabState extends State<StudentsTab> {
  String _query = '';

  /// Loads the class list (a CSV or text file, "number;name" per line) for
  /// every exam of the course.
  Future<void> _pickRoster() async {
    final picked = await FilePicker.pickFiles(
      type: FileType.custom,
      allowedExtensions: const ['csv', 'txt'],
    );
    if (picked.isEmpty || !mounted) return;
    final text = utf8.decode(
      await picked.single.readAsBytes(),
      allowMalformed: true,
    );
    final roster = readRoster(text);
    if (roster.students.isEmpty) {
      _toast(
        'Listede öğrenci bulunamadı',
        'Her satır numara;ad soyad biçiminde olmalı. Örnek: 12345678901;Ali Yılmaz',
      );
      return;
    }
    await appState.setCourseRoster(widget.course, roster.students);
    if (!mounted) return;
    final notes = [
      if (roster.unread.isNotEmpty)
        '${roster.unread.length} satırda numara okunamadı. Excel numarayı '
            '1,2E+10 gibi yazmış olabilir.',
      if (roster.duplicates.isNotEmpty)
        '${roster.duplicates.length} numara iki kez geçiyor, ilki alındı.',
    ];
    _toast('${roster.students.length} öğrenci eklendi', notes.join(' '));
    setState(() {});
  }

  void _toast(String title, String description) {
    ShadToaster.of(context).show(
      ShadToast(
        title: Text(title),
        description: description.isEmpty ? null : Text(description),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = ShadTheme.of(context);
    final (:students, :unidentified) = courseStudents(widget.course);
    final query = _query.trim().toLowerCase();
    final shown = query.isEmpty
        ? students
        : students
              .where(
                (s) =>
                    s.number.contains(query) ||
                    (s.name?.toLowerCase().contains(query) ?? false),
              )
              .toList();
    final roster = widget.course.roster;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const SizedBox(height: 12),
        ShadButton.outline(
          leading: const Icon(LucideIcons.users, size: 16),
          enabled: widget.course.exams.isNotEmpty,
          onPressed: _pickRoster,
          child: Text(
            roster.isEmpty
                ? 'Sınıf listesi yükle'
                : 'Sınıf listesi: ${roster.length} öğrenci (değiştir)',
          ),
        ),
        if (roster.isEmpty)
          Padding(
            padding: const EdgeInsets.only(top: 6),
            child: Text(
              'Liste yüklenince numaralar listeyle eşleşir, isimler de görünür.',
              style: theme.textTheme.muted,
            ),
          ),
        const SizedBox(height: 12),
        if (students.isEmpty && unidentified.isEmpty)
          ShadCard(
            title: const Text('Henüz öğrenci yok'),
            description: const Text(
              'Kâğıt okuttukça öğrenciler burada listelenir.',
            ),
          )
        else ...[
          ShadInput(
            leading: const Icon(LucideIcons.search, size: 16),
            placeholder: const Text('Numara veya ad ara'),
            onChanged: (value) => setState(() => _query = value),
          ),
          const SizedBox(height: 8),
          Text(
            '${students.length} öğrenci. Ortalama vizenin %40’ı ile finalin '
            '%60’ı. Geçmek için finalden en az 55, ortalamadan en az 45 '
            'gerekir. Geçemeyen büte girer, büt notu finalin yerine geçer.',
            style: theme.textTheme.muted,
          ),
          const SizedBox(height: 12),
          for (final student in shown) ...[
            _StudentCard(student: student, course: widget.course),
            const SizedBox(height: 12),
          ],
          if (unidentified.isNotEmpty)
            ShadAlert(
              icon: const Icon(LucideIcons.info, size: 16),
              title: Text('${unidentified.length} kâğıtta numara okunamadı'),
              description: const Text(
                'Kâğıdı açıp numarayı düzeltirseniz öğrenci burada görünür.',
              ),
            ),
        ],
      ],
    );
  }
}

class _StudentCard extends StatelessWidget {
  const _StudentCard({required this.student, required this.course});

  final StudentSummary student;
  final CourseEntry course;

  @override
  Widget build(BuildContext context) {
    final theme = ShadTheme.of(context);
    final bold = theme.textTheme.small.copyWith(fontWeight: FontWeight.w600);
    final muted = theme.textTheme.muted;
    bool held(String kind) =>
        course.exams.any((e) => (e.info.examKind ?? '') == kind);

    String format(double value) {
      final rounded = (value * 10).round() / 10;
      return rounded == rounded.roundToDouble()
          ? rounded.toStringAsFixed(0)
          : rounded.toStringAsFixed(1).replaceAll('.', ',');
    }

    TableRow row(String label, Widget value, {StudentExam? open}) => TableRow(
      children: [
        GestureDetector(
          onTap: open == null
              ? null
              : () => Navigator.of(context).push(
                  MaterialPageRoute<void>(
                    builder: (_) =>
                        SheetReviewPage(exam: open.exam, record: open.sheet),
                  ),
                ),
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 7),
            child: Text(
              label,
              style: open == null
                  ? bold
                  : bold.copyWith(
                      decoration: TextDecoration.underline,
                      decorationColor: theme.colorScheme.border,
                    ),
            ),
          ),
        ),
        Align(alignment: Alignment.centerRight, child: value),
      ],
    );

    // A grade, "--" when the exam was held but the student has no sheet in
    // it, nothing when the exam was not held yet.
    TableRow? gradeRow(String label, String kind, StudentExam? exam) {
      if (exam == null && !held(kind)) return null;
      final grade = exam?.grade;
      return row(
        label,
        Text(
          grade == null ? '--' : format(grade),
          style: grade == null ? muted : theme.textTheme.small,
        ),
        open: exam,
      );
    }

    final midterm = student.slots['Vize'];
    final finalExam = student.exam('Final');
    final resit = student.exam('Bütünleme');
    final average = student.average;
    final rows = <TableRow?>[
      gradeRow(
        midterm?.kind == 'Mazeret' ? 'Mazeret' : 'Vize',
        'Vize',
        midterm,
      ),
      gradeRow('Final', 'Final', finalExam),
      if (average != null) row('Ortalama', Text(format(average), style: bold)),
      if (student.needsResit) ...[
        if (resit != null)
          gradeRow('Bütünleme', 'Bütünleme', resit)
        else
          row(
            'Bütünleme',
            Text(held('Bütünleme') ? '-- GR' : 'büte kaldı', style: muted),
          ),
        if (student.resitAverage case final after?)
          row('Büt sonrası', Text(format(after), style: bold)),
      ],
    ];
    final status = average == null
        ? null
        : !student.needsResit
        ? 'Geçti'
        : resit == null
        ? (held('Bütünleme') ? 'GR' : 'Büte kaldı')
        : (student.passesWith(resit) ?? false ? 'Geçti' : 'Kaldı');

    return ShadCard(
      title: Text(student.name ?? student.number),
      description: student.name == null ? null : Text(student.number),
      trailing: !student.allConfirmed
          ? const ShadBadge.outline(child: Text('Bakılmadı'))
          : status == null
          ? null
          : status == 'Geçti'
          ? ShadBadge.secondary(child: Text(status))
          : ShadBadge.destructive(child: Text(status)),
      child: Padding(
        padding: const EdgeInsets.only(top: 12),
        child: Table(
          defaultVerticalAlignment: TableCellVerticalAlignment.middle,
          children: rows.nonNulls.toList(),
        ),
      ),
    );
  }
}

/// "PÇ2" before "PÇ10".
int compareOutcomeIds(String a, String b) {
  int number(String id) =>
      int.tryParse(RegExp(r'\d+').firstMatch(id)?.group(0) ?? '') ?? 0;
  final byNumber = number(a).compareTo(number(b));
  return byNumber != 0 ? byNumber : a.compareTo(b);
}
