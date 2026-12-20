import 'dart:io';

import 'package:PiliPlus/http/api.dart';
import 'package:PiliPlus/http/init.dart';
import 'package:PiliPlus/models/model_video.dart';
import 'package:PiliPlus/utils/recommend_filter.dart';
import 'package:PiliPlus/utils/storage_pref.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

class CalmFeedFilteredEntry {
  CalmFeedFilteredEntry({
    required this.title,
    required this.rageScore,
    required this.anxietyScore,
    required this.reasonTag,
    this.tags = const [],
  });

  final String title;
  final double rageScore;
  final double anxietyScore;
  final String reasonTag;
  final List<String> tags;
}

class CalmFeedScoreEntry {
  const CalmFeedScoreEntry({
    required this.rageScore,
    required this.anxietyScore,
  });

  final double rageScore;
  final double anxietyScore;
}

abstract final class CalmFeedService {
  static const MethodChannel _channel = MethodChannel('CalmFeed');

  static bool rageEnabled = Pref.enableCalmFeedFilter;
  static bool anxietyEnabled = Pref.enableCalmFeedAnxietyFilter;
  static bool showTags = Pref.showRcmdVideoTags;
  static bool applyToHotAndRelated = Pref.applyCalmFeedToHotAndRelated;

  // Calibrated on 455 unseen golden_eval titles (multi-label INT8 v1)
  static double rageThreshold = 0.82;
  static double anxietyThreshold = 0.85;

  /// High-signal confrontation / polarization tags to highlight in UI & prioritize
  /// inside the 64-token input window when scoring `title + tags`.
  static const Set<String> riskTags = {
    '对立', '男女对立', '引战', '诬告', '打拳', '撕逼', '互撕', '粉圈',
    '饭圈', '塌房', '网暴', '造谣', '歧视', '地域黑', '仇恨', '煽动',
    '焦虑', '割韭菜', '智商税', '洗白', '双标', '破防',
  };

  static String activeProvider = 'uninitialized';
  static double lastAvgLatencyMs = 0;
  static int totalScored = 0;
  static final List<CalmFeedFilteredEntry> filteredHistory = [];

  static final Map<String, List<String>> _tagCache = {};
  static final Map<String, Future<List<String>>> _tagInFlight = {};
  static final Map<String, CalmFeedScoreEntry> _scoreCache = {};

  static List<String>? getCachedTags(String? bvid) =>
      bvid == null ? null : _tagCache[bvid];

  static CalmFeedScoreEntry? getCachedScore(String? bvid) =>
      bvid == null ? null : _scoreCache[bvid];

  static bool isRiskTag(String tag) =>
      riskTags.any((k) => tag.contains(k));

  /// Prioritizes risk tags first so they never get truncated past seq_len=64.
  static String buildModelInput(String title, List<String>? tags) {
    if (tags == null || tags.isEmpty) return title;
    final prioritized = [
      ...tags.where(isRiskTag),
      ...tags.where((t) => !isRiskTag(t)),
    ];
    return '$title ${prioritized.take(6).join(" ")}';
  }

  static Future<List<String>> fetchVideoTags(String bvid) {
    final cached = _tagCache[bvid];
    if (cached != null) return Future.value(cached);
    final pending = _tagInFlight[bvid];
    if (pending != null) return pending;

    final future = () async {
      try {
        final res = await Request().get(
          Api.videoTags,
          queryParameters: {'bvid': bvid},
        );
        final data = res.data;
        if (data is Map && data['code'] == 0 && data['data'] is List) {
          final tags = <String>[
            for (final elem in (data['data'] as List))
              if (elem is Map && elem['tag_name'] is String)
                (elem['tag_name'] as String).trim(),
          ];
          _tagCache[bvid] = tags;
          if (_tagCache.length > 800) {
            _tagCache.remove(_tagCache.keys.first);
          }
          return tags;
        }
      } catch (e) {
        if (kDebugMode) {
          debugPrint('CalmFeedService.fetchVideoTags($bvid) error: $e');
        }
      } finally {
        _tagInFlight.remove(bvid);
      }
      return const <String>[];
    }();
    _tagInFlight[bvid] = future;
    return future;
  }

  static Future<void> _prefetchTagsBounded(
    List<String> bvids, {
    int concurrency = 4,
  }) async {
    var cursor = 0;
    Future<void> worker() async {
      while (cursor < bvids.length) {
        final idx = cursor++;
        await fetchVideoTags(bvids[idx]);
      }
    }

    await Future.wait([
      for (var i = 0; i < concurrency && i < bvids.length; i++) worker(),
    ]);
  }

  static Future<Map<String, dynamic>> getStatus() async {
    if (kIsWeb || !Platform.isAndroid) {
      activeProvider = 'unsupported-platform';
      return {'activeProvider': activeProvider, 'fallbackLog': const <String>[]};
    }
    try {
      final res = await _channel.invokeMapMethod<String, dynamic>('getStatus');
      activeProvider = (res?['activeProvider'] as String?) ?? 'unknown';
      return res ?? const {};
    } catch (e) {
      activeProvider = 'error';
      return {'activeProvider': 'error', 'fallbackLog': [e.toString()]};
    }
  }

  /// Runs a SINGLE on-device 2-head multi-label forward pass (`~2.1ms` on SM8650).
  /// When `showTags` is enabled, prefetches video tags (cached, 4-way bounded)
  /// and feeds `title + prioritized tags` into the model so disguised rage-bait
  /// titles (like "现在踩刹车已经不管用了！" tagged "对立 诬告") are caught.
  /// Removes matched items IN PLACE in descending order to preserve concrete List<T>.
  static Future<List<T>> filterDynamicItems<T>(List<T> items) async {
    final needScore = rageEnabled || anxietyEnabled;
    if ((!needScore && !showTags) || items.isEmpty || kIsWeb || !Platform.isAndroid) {
      return items;
    }

    if (showTags) {
      final bvids = <String>[
        for (final item in items)
          if (item is BaseVideoItemModel &&
              item.bvid != null &&
              item.bvid!.isNotEmpty &&
              !_tagCache.containsKey(item.bvid))
            item.bvid!,
      ];
      if (bvids.isNotEmpty) {
        await _prefetchTagsBounded(bvids, concurrency: 4);
      }
    }

    if (!needScore) return items;

    final toCheckIdx = <int>[];
    final toCheckInputs = <String>[];
    final toCheckRawTitles = <String>[];
    final toCheckBvids = <String?>[];
    final toCheckTags = <List<String>>[];

    for (var i = 0; i < items.length; i++) {
      final item = items[i];
      if (item is! BaseVideoItemModel) continue;
      if (RecommendFilter.exemptFilterForFollowed && item.isFollowed) {
        continue;
      }
      final tags = showTags ? (getCachedTags(item.bvid) ?? const <String>[]) : const <String>[];
      toCheckIdx.add(i);
      toCheckRawTitles.add(item.title);
      toCheckBvids.add(item.bvid);
      toCheckTags.add(tags);
      toCheckInputs.add(buildModelInput(item.title, tags));
    }
    if (toCheckInputs.isEmpty) return items;

    try {
      final raw = await _channel.invokeListMethod<dynamic>(
        'scoreBatch',
        {'titles': toCheckInputs},
      );
      if (raw == null || raw.length != toCheckInputs.length) {
        return items;
      }

      final dropIndices = <int>[];
      var totalMs = 0.0;
      for (var j = 0; j < raw.length; j++) {
        final entry = Map<String, dynamic>.from(raw[j] as Map);
        final rageScore = (entry['rageScore'] as num?)?.toDouble() ?? 0.0;
        final anxietyScore = (entry['anxietyScore'] as num?)?.toDouble() ?? 0.0;
        final latency = (entry['latencyMs'] as num?)?.toDouble() ?? 0.0;
        final provider = entry['provider'] as String?;
        if (provider != null && provider.isNotEmpty) {
          activeProvider = provider;
        }
        final bvid = toCheckBvids[j];
        if (bvid != null && bvid.isNotEmpty) {
          _scoreCache[bvid] = CalmFeedScoreEntry(
            rageScore: rageScore,
            anxietyScore: anxietyScore,
          );
          if (_scoreCache.length > 800) {
            _scoreCache.remove(_scoreCache.keys.first);
          }
        }
        totalMs += latency;
        totalScored++;

        final hitRage = rageEnabled && rageScore >= rageThreshold;
        final hitAnxiety = anxietyEnabled && anxietyScore >= anxietyThreshold;
        if (hitRage || hitAnxiety) {
          dropIndices.add(toCheckIdx[j]);
          final tag = hitRage && hitAnxiety
              ? '引战+焦虑'
              : (hitRage ? '引战' : '焦虑引流');
          filteredHistory.insert(
            0,
            CalmFeedFilteredEntry(
              title: toCheckRawTitles[j],
              rageScore: rageScore,
              anxietyScore: anxietyScore,
              reasonTag: tag,
              tags: toCheckTags[j],
            ),
          );
          if (filteredHistory.length > 120) {
            filteredHistory.removeLast();
          }
        }
      }
      lastAvgLatencyMs = totalMs / raw.length;
      for (var k = dropIndices.length - 1; k >= 0; k--) {
        items.removeAt(dropIndices[k]);
      }
      return items;
    } catch (e) {
      if (kDebugMode) {
        debugPrint('CalmFeedService.filterDynamicItems error: $e');
      }
      return items;
    }
  }
}
