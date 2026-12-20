import 'package:PiliPlus/http/loading_state.dart';
import 'package:PiliPlus/http/video.dart';
import 'package:PiliPlus/models/model_hot_video_item.dart';
import 'package:PiliPlus/pages/common/common_list_controller.dart';
import 'package:PiliPlus/services/calm_feed_service.dart';
import 'package:get/get.dart';

class RelatedController
    extends CommonListController<List<HotVideoItemModel>?, HotVideoItemModel> {
  RelatedController({this.autoQuery = true});
  String bvid = Get.arguments['bvid'];
  final bool autoQuery;

  @override
  void onInit() {
    super.onInit();
    if (autoQuery) {
      queryData();
    }
  }

  @override
  Future<LoadingState<List<HotVideoItemModel>?>> customGetData() async {
    final res = await VideoHttp.relatedVideoList(bvid: bvid);
    if (CalmFeedService.applyToHotAndRelated) {
      if (res case Success(:final response)) {
        if (response != null) {
          await CalmFeedService.filterDynamicItems(response);
        }
      }
    }
    return res;
  }
}
