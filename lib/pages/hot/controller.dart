import 'package:PiliPlus/http/loading_state.dart';
import 'package:PiliPlus/http/video.dart';
import 'package:PiliPlus/models/model_hot_video_item.dart';
import 'package:PiliPlus/pages/common/common_controller.dart'
    show RefreshImplMixin;
import 'package:PiliPlus/pages/common/common_list_controller.dart';
import 'package:PiliPlus/services/calm_feed_service.dart';

class HotController
    extends CommonListController<List<HotVideoItemModel>, HotVideoItemModel>
    with RefreshImplMixin {
  @override
  void onInit() {
    super.onInit();
    queryData();
  }

  @override
  Future<LoadingState<List<HotVideoItemModel>>> customGetData() async {
    final res = await VideoHttp.hotVideoList(
      pn: page,
      ps: 20,
    );
    if (CalmFeedService.applyToHotAndRelated) {
      if (res case Success(:final response)) {
        await CalmFeedService.filterDynamicItems(response);
      }
    }
    return res;
  }
}
