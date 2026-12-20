import 'package:PiliPlus/http/video.dart';
import 'package:PiliPlus/models/common/rcmd_source.dart';
import 'package:PiliPlus/pages/rcmd/controller.dart';
import 'package:PiliPlus/pages/setting/models/model.dart';
import 'package:PiliPlus/pages/setting/widgets/select_dialog.dart';
import 'package:PiliPlus/services/calm_feed_service.dart';
import 'package:PiliPlus/utils/recommend_filter.dart';
import 'package:PiliPlus/utils/storage.dart';
import 'package:PiliPlus/utils/storage_key.dart';
import 'package:PiliPlus/utils/storage_pref.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_smart_dialog/flutter_smart_dialog.dart';
import 'package:get/get.dart';
import 'package:material_ui/material_ui.dart' hide StatefulBuilder;

List<SettingsModel> get recommendSettings => [
  NormalModel(
    title: '首页推荐来源',
    getSubtitle: () => Pref.rcmdSource.label,
    leading: const Icon(Icons.swap_horiz_outlined),
    onTap: _showRcmdSourceDialog,
  ),
  SwitchModel(
    title: '保留首页推荐刷新',
    subtitle: '下拉刷新时保留上次内容',
    leading: const Icon(Icons.refresh),
    setKey: SettingBoxKey.enableSaveLastData,
    defaultVal: true,
    onChanged: (value) {
      try {
        Get.find<RcmdController>()
          ..enableSaveLastData = value
          ..lastRefreshAt = null;
      } catch (e) {
        if (kDebugMode) debugPrint('$e');
      }
    },
  ),
  SwitchModel(
    title: '显示上次看到位置提示',
    subtitle: '保留上次推荐时，在上次刷新位置显示提示',
    leading: const Icon(Icons.tips_and_updates_outlined),
    setKey: SettingBoxKey.savedRcmdTip,
    defaultVal: true,
    onChanged: (value) {
      try {
        Get.find<RcmdController>()
          ..savedRcmdTip = value
          ..lastRefreshAt = null;
      } catch (e) {
        if (kDebugMode) debugPrint('$e');
      }
    },
  ),
  getVideoFilterSelectModel(
    title: '点赞率',
    suffix: '%',
    key: SettingBoxKey.minLikeRatioForRecommend,
    values: [0, 1, 2, 3, 4],
    onChanged: (value) => RecommendFilter.minLikeRatioForRecommend = value,
    filterScope: 'Web推荐、热门、分区',
  ),
  getBanWordModel(
    title: '标题关键词过滤',
    key: SettingBoxKey.banWordForRecommend,
    onChanged: (value) {
      RecommendFilter.rcmdRegExp = value;
      RecommendFilter.enableFilter = value.pattern.isNotEmpty;
    },
    banScope: '推荐、热门、分区、相关视频',
  ),
  SwitchModel(
    title: '一键过滤引战/带节奏标题（CalmFeed）',
    subtitle: '端侧多标签模型（引战头）本地识别群体对立与阴阳怪气（默认豁免已关注 UP）',
    leading: const Icon(Icons.cleaning_services_outlined),
    setKey: SettingBoxKey.enableCalmFeedFilter,
    defaultVal: false,
    onChanged: (value) {
      CalmFeedService.rageEnabled = value;
      if (value) {
        CalmFeedService.getStatus();
      }
    },
  ),
  SwitchModel(
    title: '一键过滤焦虑引流/恐慌标题（CalmFeed）',
    subtitle: '同一模型零额外开销识别“普通人再不/35岁完蛋/马上删速看/副业暴利”等焦虑钩子',
    leading: const Icon(Icons.spa_outlined),
    setKey: SettingBoxKey.enableCalmFeedAnxietyFilter,
    defaultVal: false,
    onChanged: (value) {
      CalmFeedService.anxietyEnabled = value;
      if (value) {
        CalmFeedService.getStatus();
      }
    },
  ),
  SwitchModel(
    title: '显示推荐视频标签（CalmFeed 标签增强）',
    subtitle: '在首页卡片展示并高亮风险标签，点击可查看全部标签与评分；开启后同时把标签喂给模型提升识别率',
    leading: const Icon(Icons.label_outline),
    setKey: SettingBoxKey.showRcmdVideoTags,
    defaultVal: false,
    onChanged: (value) {
      CalmFeedService.showTags = value;
      try {
        Get.find<RcmdController>().loadingState.refresh();
      } catch (e) {
        if (kDebugMode) debugPrint('$e');
      }
    },
  ),
  SwitchModel(
    title: 'CalmFeed 也应用于热门与详情页相关视频',
    subtitle: '开启后热门榜与视频播放页下方“相关推荐”同步走引战/焦虑/标签增强过滤（默认豁免已关注 UP）',
    leading: const Icon(Icons.local_fire_department_outlined),
    setKey: SettingBoxKey.applyCalmFeedToHotAndRelated,
    defaultVal: false,
    onChanged: (value) {
      CalmFeedService.applyToHotAndRelated = value;
    },
  ),
  NormalModel(
    title: 'CalmFeed 过滤记录与状态',
    leading: const Icon(Icons.analytics_outlined),
    getSubtitle: () =>
        '后端: ${CalmFeedService.activeProvider} · 均值 ${CalmFeedService.lastAvgLatencyMs.toStringAsFixed(1)}ms · 已拦截 ${CalmFeedService.filteredHistory.length} 条',
    onTap: (context, setState) {
      showDialog(
        context: context,
        builder: (ctx) => AlertDialog(
          title: const Text('CalmFeed 端侧过滤记录'),
          content: SizedBox(
            width: double.maxFinite,
            height: 360,
            child: CalmFeedService.filteredHistory.isEmpty
                ? const Center(child: Text('暂无拦截记录（开启任一开关后刷新首页即可生效）'))
                : ListView.builder(
                    itemCount: CalmFeedService.filteredHistory.length,
                    itemBuilder: (_, idx) {
                      final e = CalmFeedService.filteredHistory[idx];
                      final tagLine = e.tags.isEmpty
                          ? ''
                          : '\n标签: ${e.tags.take(6).join(" · ")}';
                      return ListTile(
                        dense: true,
                        title: Text(e.title),
                        subtitle: Text(
                          '[${e.reasonTag}] 引战=${e.rageScore.toStringAsFixed(3)} · 焦虑=${e.anxietyScore.toStringAsFixed(3)}$tagLine',
                        ),
                      );
                    },
                  ),
          ),
          actions: [
            TextButton(
              onPressed: () {
                CalmFeedService.filteredHistory.clear();
                Navigator.of(ctx).pop();
                setState();
              },
              child: const Text('清空'),
            ),
            TextButton(
              onPressed: () => Navigator.of(ctx).pop(),
              child: const Text('关闭'),
            ),
          ],
        ),
      );
    },
  ),
  getBanWordModel(
    title: '分区关键词过滤',
    key: SettingBoxKey.banWordForZone,
    onChanged: (value) {
      VideoHttp.zoneRegExp = value;
      VideoHttp.enableFilter = value.pattern.isNotEmpty;
    },
    banScope: 'App推荐、热门、分区',
  ),
  getVideoFilterSelectModel(
    title: '视频时长',
    suffix: 's',
    key: SettingBoxKey.minDurationForRcmd,
    values: [0, 30, 60, 90, 120],
    onChanged: (value) => RecommendFilter.minDurationForRcmd = value,
    filterScope: '推荐、相关视频',
  ),
  getVideoFilterSelectModel(
    title: '播放量',
    key: SettingBoxKey.minPlayForRcmd,
    values: [0, 50, 100, 500, 1000],
    onChanged: (value) => RecommendFilter.minPlayForRcmd = value,
    filterScope: '推荐、热门、分区、相关视频',
  ),
  SwitchModel(
    title: '已关注UP豁免推荐过滤',
    subtitle: '推荐中已关注用户发布的内容不会被过滤',
    leading: const Icon(Icons.favorite_border_outlined),
    setKey: SettingBoxKey.exemptFilterForFollowed,
    defaultVal: true,
    onChanged: (value) => RecommendFilter.exemptFilterForFollowed = value,
  ),
  SwitchModel(
    title: '过滤器也应用于详情页相关视频',
    subtitle: '其它（如热门视频、搜索等）均不受过滤器影响，无法豁免相关视频中的已关注UP',
    leading: const Icon(Icons.explore_outlined),
    setKey: SettingBoxKey.applyFilterToRelatedVideos,
    defaultVal: true,
    onChanged: (value) => RecommendFilter.applyFilterToRelatedVideos = value,
  ),
];

Future<void> _showRcmdSourceDialog(
  BuildContext context,
  VoidCallback setState,
) async {
  final res = await showDialog<RcmdSource>(
    context: context,
    builder: (context) => SelectDialog<RcmdSource>(
      title: '首页推荐来源',
      value: Pref.rcmdSource,
      values: RcmdSource.values.map((e) => (e, e.label)).toList(),
      subtitleBuilder: (context, index, type) {
        if (type == .desktop) {
          return const Text(
            '沿用公开的网页推荐接口，按哔哩哔哩官方 Windows 客户端'
            '首页实际发送的参数组合请求，不涉及私有接口与设备指纹',
          );
        }
        return null;
      },
    ),
  );
  if (res != null) {
    _switchRcmdSource(res, setState);
  }
}

void _switchRcmdSource(RcmdSource value, VoidCallback setState) {
  // 同步旧键（旧版本只有 app / web 二选一），保证降级后语义一致
  GStorage.setting
      .put(SettingBoxKey.appRcmd, value == RcmdSource.app)
      .whenComplete(setState);
  GStorage.setting.put(SettingBoxKey.rcmdSource, value.index);
  try {
    Get.find<RcmdController>()
      ..rcmdSource = value
      ..lastRefreshAt = null
      // 用 onReload 而不是 onRefresh：切换来源后不应把旧来源的列表
      // 拼到新来源的数据前面（"保留上次内容"只在同一来源内生效）
      ..onReload();
  } catch (e) {
    if (kDebugMode) debugPrint('$e');
  }
  SmartDialog.showToast('已切换为${value.label}');
}
