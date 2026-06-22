"""Episode forward for MSFIN (kept out of models/)."""
import torch


def local_shape(sele_local_shot, sele_local_query, args):
    _, c, n = sele_local_shot.shape
    sele_local_shot = sele_local_shot.reshape(args.way, -1, c, n)
    sele_local_shot = sele_local_shot.permute(0, 2, 1, 3).reshape(args.way, c, -1)

    sele_local_query = sele_local_query.reshape(args.way * args.query, -1, c, n)
    sele_local_query = sele_local_query.permute(0, 2, 1, 3).reshape(args.way * args.query, c, -1)

    return sele_local_shot, sele_local_query


def msfin_episode_forward(model, data, args):
    """Shared train/eval forward for one meta-batch. Returns logits or (logits, aux_logits) when model.training."""
    k = args.way * args.shot
    model.module.mode = 'encoder'
    data1, data2 = model(data)
    data_shot1, data_query1 = data1[:k], data1[k:]
    data_shot2, data_query2 = data2[:k], data2[k:]

    if args.shot > 1:
        data_shot1 = data_shot1.view(args.shot, args.way, *data_shot1.shape[1:])
        data_shot2 = data_shot2.view(args.shot, args.way, *data_shot2.shape[1:])
        data_shot1 = data_shot1.mean(dim=0)
        data_shot2 = data_shot2.mean(dim=0)

    model.module.mode = 'local_feat1'
    local_shot1 = model(data_shot1)
    local_query1 = model(data_query1)

    model.module.mode = 'local_feat2'
    local_shot2 = model(data_shot2)
    local_query2 = model(data_query2)

    model.module.mode = 'msfn1'
    glo_shot1 = model(data_shot1)
    glo_query1 = model(data_query1)
    sele_local_shot1 = model(local_shot1)
    sele_local_query1 = model(local_query1)
    sele_local_shot1, sele_local_query1 = local_shape(sele_local_shot1, sele_local_query1, args)

    model.module.mode = 'msfn2'
    glo_shot2 = model(data_shot2)
    glo_query2 = model(data_query2)
    sele_local_shot2 = model(local_shot2)
    sele_local_query2 = model(local_query2)
    sele_local_shot2, sele_local_query2 = local_shape(sele_local_shot2, sele_local_query2, args)

    model.module.mode = 'mfin'
    all_shot = torch.cat((glo_shot1, glo_shot2, sele_local_shot1, sele_local_shot2), dim=-1)
    all_qry = torch.cat((glo_query1, glo_query2, sele_local_query1, sele_local_query2), dim=-1)

    return model((all_shot, all_qry))
