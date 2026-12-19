import 'src/rust/api/reader.dart';

/// Turkish explanation of a review issue reported by the reader.
String reviewText(IssueResult issue) {
  final field = fieldText(issue.field);
  switch (issue.reason) {
    case 'low_confidence':
      return '$field net okunamadı.';
    case 'blank_field':
      return '$field boş görünüyor.';
    case 'ambiguous_corrected_score':
      return '$field üzerinde düzeltme var, son yazılan değere bakın.';
    case 'total_mismatch':
      return 'Soru puanlarının toplamı nottan farklı.';
    case 'score_exceeds_maximum':
      return '$field tam puandan büyük.';
    case 'invalid_candidate':
      return '$field sayı olarak okunamadı.';
    case 'roster_near_match':
      return 'Numara, listedeki bir öğrenciden tek hane farklı. Kontrol edin.';
    case 'unresolved_student_identity':
      return 'Öğrenci bulunamadı, numaraya bakın.';
    case 'conflicting_question_score':
      return '$field farklı yerlerde farklı okundu.';
    case 'student_number_length':
      return 'Numara 11 hane değil (${issue.detail ?? ''}).';
    case 'header_unverified':
      return 'Kâğıdın dersi ya da sınav türü okunamadı. Bu sınava ait olduğundan emin olun.';
    case 'column_count':
      final parts = (issue.detail ?? '').split('/');
      return parts.length == 2
          ? 'Kâğıtta ${parts[0]} soru var, bu sınavda ${parts[1]}. Puanlar kaymış olabilir. Sınavı silip kâğıttan yeniden kurun.'
          : 'Bir hücrede iki ayrı puan var. Kâğıtta sınavdakinden fazla soru olabilir. Sınavı silip kâğıttan yeniden kurun.';
    case 'page_failed':
      return 'Kâğıt okunamadı, tekrar deneyin.';
    default:
      return '$field kontrol edilmeli.';
  }
}

String fieldText(String field) {
  final question = RegExp(r'question (\w+) score').firstMatch(field);
  if (question != null) {
    // The domain normalises `S3` to `3`; show it as printed on the sheet.
    final id = question.group(1)!;
    return '${RegExp(r'^\d+$').hasMatch(id) ? 'S$id' : id} puanı';
  }
  if (field.contains('declared total')) return 'Toplam not';
  if (field.contains('student number')) return 'Öğrenci numarası';
  if (field.contains('student')) return 'Öğrenci bilgisi';
  if (field.contains('page outline')) return 'Kâğıdın konumu';
  if (field.contains('score')) return 'Soru puanı';
  return 'Bu alan';
}
