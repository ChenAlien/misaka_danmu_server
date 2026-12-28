"""匹配后备多源补充导入编排。

在主源匹配后备下载成功后，把同一集在其他匹配源的弹幕也导入到主源所属的
同一作品，供「合并输出」（danmakuMergeOutputEnabled）合并多源弹幕使用。

注意：不改动流控完整性校验覆盖的文件；通过缓存记录把匹配阶段收集的补充源
传递给 /comment 流程，再以独立后台任务完成下载与入库。
"""

import asyncio
import logging
from typing import Any, Optional
from weakref import WeakValueDictionary

from src.rate_limiter import RateLimitExceededError
from src.schemas.import_schemas import DanmakuEpisodeCreate
from src.schemas.media_types import is_movie_type
from src.services.cache_service import get_cache_service
from src.services.service_container import (
    get_database_service,
    get_rate_limiter,
    get_scraper_manager,
)
from src.utils.danmaku.progress import progress_range
from src.utils.diagnostics.task_exceptions import (
    TaskFailed,
    TaskPauseForRateLimit,
    TaskSuccess,
)
from src.workflows.danmaku_import import save_danmaku_for_episode
from src.workflows.fallback_episodes import get_fallback_episodes

logger = logging.getLogger(__name__)

MULTI_SOURCE_EXTRA_CACHE_PREFIX = "multi_source_extra_"
MULTI_SOURCE_EXTRA_CACHE_TTL = 1800
_creation_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()


def multi_source_extra_cache_key(real_anime_id: int, episode_number: int) -> str:
    """返回某作品某集的多源补充记录缓存键。"""
    return f"{MULTI_SOURCE_EXTRA_CACHE_PREFIX}{real_anime_id}_{episode_number}"


async def register_multi_source_extra(
    *,
    real_anime_id: int,
    episode_number: int,
    primary_source_episode_number: Optional[int],
    final_title: str,
    display_title: str,
    final_season: int,
    media_type: str,
    image_url: Optional[str],
    year: Optional[int],
    extra_sources: list[dict[str, Any]],
) -> None:
    """缓存主源匹配结果附带的补充源清单，等待 /comment 主源保存成功后触发。"""
    if not extra_sources:
        return
    cache = get_cache_service()
    if cache is None:
        logger.debug("缓存服务未初始化，跳过多源补充记录注册")
        return
    record = {
        "real_anime_id": real_anime_id,
        "episode_number": episode_number,
        "primary_source_episode_number": primary_source_episode_number,
        "final_title": final_title,
        "display_title": display_title,
        "final_season": final_season,
        "media_type": media_type,
        "image_url": image_url,
        "year": year,
        "extra_sources": extra_sources,
    }
    try:
        await cache.set(
            key=multi_source_extra_cache_key(real_anime_id, episode_number),
            value=record,
            ttl=MULTI_SOURCE_EXTRA_CACHE_TTL,
            region="default",
        )
    except Exception as exc:
        logger.warning("注册多源补充记录失败: %s", exc)


async def download_extra_source_comments(
    task_session: Optional[Any],
    progress_callback: Any,
    *,
    real_anime_id: int,
    provider: str,
    media_id: str,
    episode_number: int,
    source_episode_number: Optional[int],
    final_title: str,
    media_type: str,
    scraper_manager: Any = None,
    rate_limiter: Any = None,
    config_service: Any = None,
) -> None:
    """下载单个补充匹配源的目标分集并关联到主源所属的同一作品。

    仅在主源下载并入库成功后由后台任务调用；源站没有目标分集或已有同源弹幕时
    以成功跳过处理，不影响主源播放。任务通过 TaskSuccess/TaskFailed 标记终态。
    """
    scraper_manager = scraper_manager or get_scraper_manager()
    rate_limiter = rate_limiter or get_rate_limiter()
    db = get_database_service()
    scraper = scraper_manager.get_scraper(provider)
    if scraper is None:
        logger.info("多源补充导入跳过：弹幕源 %s 未加载", provider)
        raise TaskSuccess("弹幕源未加载，跳过补充导入", result={"skipped": True, "provider": provider})

    target_index = source_episode_number if source_episode_number is not None else episode_number
    try:
        episodes = await get_fallback_episodes(scraper_manager, provider, media_id, db_media_type=media_type)
    except Exception as exc:
        logger.warning("多源补充导入获取分集失败 [%s:%s]: %s", provider, media_id, exc)
        raise TaskFailed(f"获取 {provider} 分集列表失败: {exc}") from exc
    if not episodes:
        raise TaskFailed(f"弹幕源 {provider} 没有分集列表，跳过多源补充导入")

    target_episode = next((ep for ep in episodes if ep.episodeIndex == target_index), None)
    if target_episode is None and is_movie_type(media_type):
        target_episode = next((ep for ep in episodes if ep.episodeIndex == 1), episodes[0])
    if target_episode is None:
        logger.info("多源补充导入跳过：%s 没有第 %s 集", provider, target_index)
        raise TaskSuccess(
            f"{provider} 没有第 {target_index} 集，跳过补充导入",
            result={"skipped": True, "provider": provider},
        )

    async with db.transaction():
        source = await db.source.get_by_provider_and_media(real_anime_id, provider, media_id)
        existing = await db.episode.get_by_source_and_index(source.id, episode_number) if source else None
    if existing is not None and (
        existing.danmakuLocked or (existing.commentCount and existing.danmakuFilePath)
    ):
        logger.info("多源补充导入跳过：%s 第 %s 集已有弹幕或已锁定", provider, episode_number)
        raise TaskSuccess(
            "同源分集已有弹幕，跳过补充导入",
            result={"skipped": True, "provider": provider},
        )

    await progress_callback(10, f"开始下载补充源 {provider} 弹幕...")
    provider_episode_raw = str(target_episode.episodeId)
    actual_episode_id = provider_episode_raw
    if actual_episode_id.startswith("http"):
        try:
            parsed_id = await scraper.get_id_from_url(actual_episode_id)
            if parsed_id:
                actual_episode_id = scraper.format_episode_id_for_comments(parsed_id)
        except Exception as exc:
            logger.warning("多源补充导入 URL 解析失败 [%s]: %s", provider, exc)

    try:
        await rate_limiter.check_fallback("match", provider)
        comments = await scraper.get_comments(
            actual_episode_id,
            progress_callback=progress_range(progress_callback, 10, 59),
            pool="match",
        )
    except RateLimitExceededError as exc:
        raise TaskPauseForRateLimit(
            retry_after_seconds=exc.retry_after_seconds,
            message=f"补充源 {provider} 速率受限，将在 {exc.retry_after_seconds:.0f} 秒后重试...",
        ) from exc

    if not comments:
        raise TaskFailed(f"补充源 {provider} 未获取到弹幕，源站可能暂时不可用")

    await progress_callback(60, "创建补充源条目...")
    async with _creation_locks.setdefault(real_anime_id, asyncio.Lock()), db.transaction():
        source_id = await db.source.link_source_to_anime(real_anime_id, provider, media_id)

    await progress_callback(80, "保存补充源弹幕...")
    added_count = await save_danmaku_for_episode(
        None,
        comments,
        config_service,
        fire_threshold=scraper.likes_fire_threshold,
        progress_callback=progress_callback,
        create_episode=DanmakuEpisodeCreate(
            anime_id=real_anime_id,
            source_id=source_id,
            episode_index=episode_number,
            title=str(target_episode.title),
            url=target_episode.url,
            provider_episode_id=provider_episode_raw,
        ),
    )
    await progress_callback(100, "完成")
    logger.info(
        "多源补充导入完成: %s 第%s集 [%s:%s] 写入 %s 条弹幕",
        final_title, episode_number, provider, media_id, added_count,
    )
    raise TaskSuccess(
        f"多源补充导入完成: {final_title} 第{episode_number}集 [{provider}]",
        result={
            "provider": provider,
            "comment_count": len(comments),
            "added_count": added_count,
            "episode_range": str(episode_number),
        },
    )


def _build_extra_task_factory(record: dict[str, Any], extra: dict[str, Any]) -> Any:
    """构建单个补充源下载任务的协程工厂。"""

    real_anime_id = int(record["real_anime_id"])
    episode_number = int(record["episode_number"])
    primary_source_episode = record.get("primary_source_episode_number")
    base_source_episode = (
        int(primary_source_episode) if primary_source_episode is not None else episode_number
    )
    try:
        episode_offset = int(extra.get("episode_offset") or 0)
    except (TypeError, ValueError):
        episode_offset = 0
    source_episode_index = base_source_episode + episode_offset
    provider = str(extra.get("provider") or "")
    media_id = str(extra.get("mediaId") or "")
    final_title = str(record.get("final_title") or "")
    media_type = str(record.get("media_type") or "tv_series")

    async def _task(task_session: Any, progress_callback: Any) -> None:
        await download_extra_source_comments(
            task_session,
            progress_callback,
            real_anime_id=real_anime_id,
            provider=provider,
            media_id=media_id,
            episode_number=episode_number,
            source_episode_number=source_episode_index,
            final_title=final_title,
            media_type=media_type,
        )

    return _task


async def schedule_extra_sources_for_episode(
    episode_id: int,
    task_manager: Any,
    config_service: Any,
) -> None:
    """在主源弹幕入库后，读取补充源记录并提交后台补充下载任务。

    只处理匹配后备生成的 episodeId；主源尚未成功入库（无弹幕）时等待下次请求再触发。
    """
    if episode_id < 25000000000000:
        return
    temp_id = episode_id - 25000000000000
    real_anime_id = temp_id // 1000000
    episode_number = temp_id % 10000
    if real_anime_id <= 0 or episode_number <= 0:
        return
    cache = get_cache_service()
    if cache is None:
        return
    key = multi_source_extra_cache_key(real_anime_id, episode_number)
    try:
        record = await cache.get(key, region="default")
    except Exception as exc:
        logger.debug("读取多源补充记录失败: %s", exc)
        return
    if not isinstance(record, dict):
        return
    extra_sources = record.get("extra_sources") or []
    if not extra_sources:
        return
    if str(await config_service.get("multiSourceFallbackImportEnabled", "true")).lower() != "true":
        return

    scraper_manager = get_scraper_manager()
    display_title = str(record.get("display_title") or record.get("final_title") or "")
    final_title = str(record.get("final_title") or display_title)
    final_season = int(record.get("final_season") or 1)
    media_type = str(record.get("media_type") or "tv_series")
    year = record.get("year")
    image_url = record.get("image_url") or ""

    for extra in extra_sources:
        provider = str(extra.get("provider") or "")
        media_id = str(extra.get("mediaId") or "")
        if not provider or not media_id or scraper_manager.get_scraper(provider) is None:
            continue
        unique_key = f"match_fallback_extra_{real_anime_id}_{episode_number}_{provider}_{media_id}"
        task_title = f"多源补充下载: {final_title} 第{episode_number}集 [{provider}:{media_id}]"
        try:
            task_id, _ = await task_manager.submit_task(
                _build_extra_task_factory(record, extra),
                task_title,
                unique_key=unique_key,
                task_type=None,
                task_parameters={
                    "multi_source_extra": True,
                    "animeTitle": display_title or final_title,
                    "season": final_season,
                    "episode": episode_number,
                    "provider": provider,
                    "mediaId": media_id,
                    "media_type": media_type,
                    "year": year,
                    "imageUrl": image_url,
                },
                queue_type="fallback",
            )
            logger.info(
                "已提交多源补充下载任务: %s 第%s集 [%s:%s] task=%s",
                final_title, episode_number, provider, media_id, task_id,
            )
        except Exception as exc:
            logger.warning("提交多源补充下载任务失败 [%s:%s]: %s", provider, media_id, exc)

    try:
        await cache.delete(key, region="default")
    except Exception as exc:
        logger.debug("删除多源补充记录失败: %s", exc)
