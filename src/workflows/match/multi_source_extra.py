"""匹配后备多源补充导入编排。

在主源匹配后备下载成功后，把同一集在其他匹配源的弹幕也导入到主源所属的
同一作品，供「合并输出」（danmakuMergeOutputEnabled）合并多源弹幕使用。

注意：不改动流控完整性校验覆盖的文件；通过缓存记录把匹配阶段收集的补充源
传递给 /comment 流程，再以独立后台任务完成下载与入库。
"""

import asyncio
import hashlib
import logging
from typing import Any, Optional
from weakref import WeakValueDictionary

from rapidfuzz import fuzz

from src.rate_limiter import RateLimitExceededError
from src.schemas.import_schemas import DanmakuEpisodeCreate
from src.schemas.media_types import is_movie_type
from src.services.cache_service import get_cache_service
from src.services.service_container import (
    get_database_service,
    get_metadata_service,
    get_rate_limiter,
    get_scraper_manager,
    get_task_manager,
)
from src.utils.danmaku.progress import progress_range
from src.utils.diagnostics.task_exceptions import (
    TaskFailed,
    TaskPauseForRateLimit,
    TaskSuccess,
)
from src.workflows.danmaku_import import save_danmaku_for_episode
from src.workflows.fallback_episodes import get_fallback_episodes
from src.workflows.match.online_selection import online_type_matches
from src.workflows.search.engine import unified_search

logger = logging.getLogger(__name__)

MULTI_SOURCE_EXTRA_CACHE_PREFIX = "multi_source_extra_"
MULTI_SOURCE_EXTRA_CACHE_TTL = 1800
_creation_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()


def multi_source_extra_cache_key(real_anime_id: int, episode_number: int) -> str:
    """返回某作品某集的多源补充记录缓存键。"""
    return f"{MULTI_SOURCE_EXTRA_CACHE_PREFIX}{real_anime_id}_{episode_number}"


async def download_extra_source_episodes(
    task_session: Optional[Any],
    progress_callback: Any,
    *,
    real_anime_id: int,
    provider: str,
    media_id: str,
    episode_indices: list[int],
    final_title: str,
    media_type: str,
    config_service: Any,
) -> None:
    """从单个补充源批量下载若干已导入集号并关联到同一作品。

    用于媒体库/后台手动导入后的自动多源补充：同一源只拉取一次分集列表，
    已有弹幕或锁定的分集跳过。任务通过 TaskSuccess/TaskFailed 标记终态。
    """
    scraper_manager = get_scraper_manager()
    rate_limiter = get_rate_limiter()
    db = get_database_service()
    scraper = scraper_manager.get_scraper(provider)
    if scraper is None:
        raise TaskSuccess("弹幕源未加载，跳过补充导入", result={"skipped": True, "provider": provider})
    try:
        episodes = await get_fallback_episodes(scraper_manager, provider, media_id, db_media_type=media_type)
    except Exception as exc:
        raise TaskFailed(f"获取 {provider} 分集列表失败: {exc}") from exc
    if not episodes:
        raise TaskFailed(f"弹幕源 {provider} 没有分集列表，跳过多源补充导入")
    episode_map = {ep.episodeIndex: ep for ep in episodes}

    downloaded_episodes: list[int] = []
    skipped_episodes: list[int] = []
    for position, episode_index in enumerate(episode_indices, 1):
        target_episode = episode_map.get(episode_index)
        if target_episode is None and is_movie_type(media_type):
            target_episode = episode_map.get(1) or episodes[0]
        if target_episode is None:
            skipped_episodes.append(episode_index)
            continue

        async with db.transaction():
            source = await db.source.get_by_provider_and_media(real_anime_id, provider, media_id)
            existing = await db.episode.get_by_source_and_index(source.id, episode_index) if source else None
        if existing is not None and (
            existing.danmakuLocked or (existing.commentCount and existing.danmakuFilePath)
        ):
            skipped_episodes.append(episode_index)
            continue

        await progress_callback(
            5 + int(90 * (position - 1) / max(len(episode_indices), 1)),
            f"下载补充源 {provider} 第{episode_index}集...",
        )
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
            comments = await scraper.get_comments(actual_episode_id, pool="match")
        except RateLimitExceededError as exc:
            raise TaskPauseForRateLimit(
                retry_after_seconds=exc.retry_after_seconds,
                message=f"补充源 {provider} 速率受限，将在 {exc.retry_after_seconds:.0f} 秒后重试...",
            ) from exc
        if not comments:
            skipped_episodes.append(episode_index)
            continue

        async with _creation_locks.setdefault(real_anime_id, asyncio.Lock()), db.transaction():
            source_id = await db.source.link_source_to_anime(real_anime_id, provider, media_id)
        await save_danmaku_for_episode(
            None,
            comments,
            config_service,
            fire_threshold=scraper.likes_fire_threshold,
            create_episode=DanmakuEpisodeCreate(
                anime_id=real_anime_id,
                source_id=source_id,
                episode_index=episode_index,
                title=str(target_episode.title),
                url=target_episode.url,
                provider_episode_id=provider_episode_raw,
            ),
        )
        downloaded_episodes.append(episode_index)

    await progress_callback(100, "完成")
    if not downloaded_episodes:
        raise TaskSuccess(
            f"多源补充导入跳过: {final_title} [{provider}] 无可导入分集",
            result={"skipped": True, "provider": provider, "skipped_episodes": skipped_episodes},
        )
    logger.info(
        "多源补充导入完成: %s [%s:%s] 成功 %s 集，跳过 %s 集",
        final_title, provider, media_id, len(downloaded_episodes), len(skipped_episodes),
    )
    raise TaskSuccess(
        f"多源补充导入完成: {final_title} [{provider}] 共写入 {len(downloaded_episodes)} 集",
        result={
            "provider": provider,
            "downloaded_episodes": downloaded_episodes,
            "skipped_episodes": skipped_episodes,
        },
    )


async def _run_library_multi_source_enrichment(
    task_session: Optional[Any],
    progress_callback: Any,
    *,
    anime_id: int,
    episode_indices: list[int],
    config_service: Any,
) -> None:
    """后台搜索其他匹配源并把本次导入的分集补充进同一作品。"""
    if str(await config_service.get("multiSourceFallbackImportEnabled", "true")).lower() != "true":
        raise TaskSuccess("多源补充导入未启用，跳过", result={"skipped": True})
    db = get_database_service()
    async with db.transaction():
        anime = await db.anime.get_by_id(anime_id)
        sources = await db.source.get_sources_by_anime(anime_id, order_by_priority=True)
    if anime is None:
        raise TaskSuccess("作品不存在，跳过多源补充导入", result={"skipped": True})

    scraper_manager = get_scraper_manager()
    try:
        metadata_manager = get_metadata_service()
    except Exception:
        metadata_manager = None
    try:
        raw_max = int(await config_service.get("multiSourceFallbackImportMaxSources", "10"))
    except (TypeError, ValueError):
        raw_max = 10
    max_sources = max(0, min(raw_max, 50))
    if max_sources <= 0:
        raise TaskSuccess("多源补充导入数量上限为 0，跳过", result={"skipped": True})

    existing_providers = {source.providerName for source in sources}
    is_movie = is_movie_type(anime.type)
    await progress_callback(5, "搜索其他匹配源...")
    try:
        results = await unified_search(
            search_term=anime.title,
            session=task_session,
            scraper_manager=scraper_manager,
            metadata_manager=metadata_manager,
            use_alias_expansion=True,
            use_alias_filtering=True,
            use_title_filtering=True,
            use_source_priority_sorting=False,
            title_similarity_strict_threshold=95,
            alias_similarity_threshold=70,
        )
    except Exception as exc:
        raise TaskFailed(f"多源补充搜索失败: {exc}") from exc

    # 已关联到当前作品的源也必须参与补充：例如第1集来自某源、手动导入第2集
    # 时，该源的第2集通常还不存在，需要直接按已有 media_id 补下载。
    targets: list[dict[str, str]] = []
    seen_providers: set[str] = set()
    for source in sources:
        provider = str(getattr(source, "providerName", "") or "")
        media_id = str(getattr(source, "mediaId", "") or "")
        if not provider or not media_id or provider in seen_providers:
            continue
        targets.append({"provider": provider, "media_id": media_id, "title": anime.title})
        seen_providers.add(provider)

    # 每个 provider 可能返回主篇、总集篇、特别篇、续季等多个候选；
    # 结合标题相似度与年份选择最可能是同一部作品的条目，避免误选成特别篇/剧场版。
    def _normalize_title(value: str) -> str:
        return "".join(ch.lower() for ch in str(value or "") if ch.isalnum())

    anime_title_norm = _normalize_title(anime.title)
    anime_year_raw = getattr(anime, "year", None)
    try:
        anime_year = int(anime_year_raw) if anime_year_raw is not None else None
    except (TypeError, ValueError):
        anime_year = None

    best_by_provider: dict[str, tuple[float, Any]] = {}
    for candidate in results or []:
        provider = str(getattr(candidate, "provider", "") or "")
        media_id = str(getattr(candidate, "mediaId", "") or "")
        if not provider or not media_id or provider in seen_providers:
            continue
        if scraper_manager.get_scraper(provider) is None:
            continue
        candidate_type = getattr(candidate, "type", None)
        if candidate_type is not None and not online_type_matches(candidate_type, is_movie):
            continue
        candidate_season = getattr(candidate, "season", None)
        if not is_movie and candidate_season not in (None, anime.season):
            continue
        candidate_title_norm = _normalize_title(getattr(candidate, "title", ""))
        title_score = float(fuzz.ratio(anime_title_norm, candidate_title_norm)) if anime_title_norm and candidate_title_norm else 0.0
        year_score = 0.0
        candidate_year_raw = getattr(candidate, "year", None)
        try:
            candidate_year = int(candidate_year_raw) if candidate_year_raw is not None else None
        except (TypeError, ValueError):
            candidate_year = None
        if anime_year is not None and candidate_year is not None:
            diff = abs(anime_year - candidate_year)
            year_score = 30.0 if diff == 0 else (-20.0 if diff == 1 else -40.0)
        score = title_score + year_score
        current = best_by_provider.get(provider)
        if current is None or score > current[0]:
            best_by_provider[provider] = (score, candidate)

    new_source_count = 0
    for provider, (score, candidate) in best_by_provider.items():
        if provider in seen_providers:
            continue
        if new_source_count >= max_sources:
            break
        media_id = str(getattr(candidate, "mediaId", "") or "")
        logger.info(
            "媒体库导入补充候选: %s -> [%s:%s] %s (score=%.1f)",
            anime.title, provider, media_id, getattr(candidate, "title", ""), score,
        )
        targets.append({
            "provider": provider,
            "media_id": media_id,
            "title": str(getattr(candidate, "title", "") or ""),
        })
        seen_providers.add(provider)
        new_source_count += 1

    # 只保留至少还缺本次目标集之一的源，避免无意义任务/进度日志。
    actionable_targets: list[dict[str, str]] = []
    for target in targets:
        provider = target["provider"]
        media_id = target["media_id"]
        try:
            async with db.transaction():
                source = await db.source.get_by_provider_and_media(anime_id, provider, media_id)
                if source is None:
                    actionable_targets.append(target)
                    continue
                missing = False
                for episode_index in episode_indices:
                    episode = await db.episode.get_by_source_and_index(source.id, episode_index)
                    if episode is None or not (
                        episode.danmakuLocked
                        or (episode.commentCount and episode.danmakuFilePath)
                    ):
                        missing = True
                        break
            if missing:
                actionable_targets.append(target)
        except Exception as exc:
            logger.warning("检查补充源 %s:%s 分集状态失败: %s", provider, media_id, exc)
            actionable_targets.append(target)

    if not actionable_targets:
        raise TaskSuccess("所有匹配源均已有目标分集，跳过多源补充导入", result={"skipped": True})

    summary: list[dict[str, Any]] = []
    for position, target in enumerate(actionable_targets, 1):
        provider = target["provider"]
        media_id = target["media_id"]
        title = target["title"]
        logger.info(
            "媒体库导入自动补充源: %s 第%s集 -> [%s:%s] %s",
            anime.title, ",".join(str(i) for i in episode_indices), provider, media_id, title,
        )
        try:
            await download_extra_source_episodes(
                task_session,
                progress_callback,
                real_anime_id=anime_id,
                provider=provider,
                media_id=media_id,
                episode_indices=episode_indices,
                final_title=anime.title,
                media_type=anime.type,
                config_service=config_service,
            )
        except TaskSuccess as exc:
            summary.append({"provider": provider, "mediaId": media_id, "result": getattr(exc, "result", None)})
        except Exception as exc:
            logger.warning("补充源 %s:%s 导入失败: %s", provider, media_id, exc)
            summary.append({"provider": provider, "mediaId": media_id, "error": str(exc)})
        await progress_callback(5 + int(90 * position / max(len(actionable_targets), 1)), f"完成补充源 {provider}")

    await progress_callback(100, "多源补充导入完成")
    raise TaskSuccess(
        f"多源补充导入完成: {anime.title}，处理 {len(actionable_targets)} 个补充源",
        result={"anime_id": anime_id, "episodes": episode_indices, "sources": summary},
    )


def _build_library_enrichment_task_factory(
    anime_id: int, episode_indices: list[int], config_service: Any,
) -> Any:
    """构建媒体库导入后多源补充任务的协程工厂。"""
    normalized_indices = sorted({int(index) for index in episode_indices if int(index) > 0})

    async def _task(task_session: Any, progress_callback: Any) -> None:
        await _run_library_multi_source_enrichment(
            task_session,
            progress_callback,
            anime_id=anime_id,
            episode_indices=normalized_indices,
            config_service=config_service,
        )

    return _task


async def schedule_library_multi_source_enrichment(
    *,
    anime_id: int,
    episode_indices: list[int],
    config_service: Any,
) -> None:
    """媒体库/后台手动导入成功后，提交后台任务把其他匹配源的同集弹幕补充进作品。"""
    if not episode_indices:
        return
    if str(await config_service.get("multiSourceFallbackImportEnabled", "true")).lower() != "true":
        return
    valid_indices = sorted({int(index) for index in episode_indices if int(index) > 0})
    if not valid_indices:
        return
    task_manager = get_task_manager()
    digest = hashlib.sha1(",".join(map(str, valid_indices)).encode()).hexdigest()[:8]
    unique_key = f"multi_source_enrich_{anime_id}_{digest}"
    title = f"多源补充导入: anime_id={anime_id} 第{','.join(map(str, valid_indices))}集"
    try:
        task_id, _ = await task_manager.submit_task(
            _build_library_enrichment_task_factory(anime_id, valid_indices, config_service),
            title,
            unique_key=unique_key,
            task_type=None,
            task_parameters={
                "multi_source_extra": True,
                "anime_id": anime_id,
                "episode_indices": valid_indices,
            },
            queue_type="fallback",
        )
        logger.info(
            "已提交媒体库多源补充任务: anime_id=%s 第%s集 task=%s",
            anime_id, ",".join(map(str, valid_indices)), task_id,
        )
    except Exception as exc:
        logger.warning("提交媒体库多源补充任务失败: anime_id=%s err=%s", anime_id, exc)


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
